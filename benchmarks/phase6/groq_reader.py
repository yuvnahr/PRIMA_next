"""Matched Groq transport with a durable campaign token budget."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import httpx

LIMIT = 200_000
MODEL = "openai/gpt-oss-20b"
ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


class Ledger:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, trial TEXT NOT NULL, reserved INTEGER NOT NULL,
                charged INTEGER NOT NULL, status TEXT NOT NULL, request_id TEXT
            )""")

    def remaining(self):
        with closing(sqlite3.connect(self.path)) as db:
            return LIMIT - db.execute("SELECT coalesce(sum(charged), 0) FROM calls").fetchone()[0]

    def reserve(self, trial, bound):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            used = db.execute("SELECT coalesce(sum(charged), 0) FROM calls").fetchone()[0]
            if used + bound > LIMIT:
                return None
            return db.execute(
                "INSERT INTO calls (trial, reserved, charged, status) VALUES (?, ?, ?, 'reserved')",
                (trial, bound, bound),
            ).lastrowid

    def settle(self, identifier, charge, status, request_id=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE calls SET charged = ?, status = ?, request_id = ? WHERE id = ?",
                (charge, status, request_id, identifier),
            )


def provider(trial):
    from llm.generation_config import StructuredOutputMode
    from llm.provider import OpenAICompatibleProvider, Provider, ProviderError, parse_openai_response

    class GroqReader(Provider):
        name = "groq"
        capabilities = OpenAICompatibleProvider.capabilities
        exhausted = False

        def send(self, request):
            self.validate(request)
            config = request.generation
            if config.model != MODEL:
                raise ProviderError("The Groq adapter only accepts the frozen GPT-OSS model.")
            messages = [{"role": "system", "content": request.system_prompt}] if request.system_prompt else []
            messages.append({"role": "user", "content": request.prompt})
            body = {
                "model": MODEL, "messages": messages, "temperature": config.temperature, "seed": config.seed,
                "max_completion_tokens": config.max_output_tokens, "reasoning_effort": "low", "stream": False,
            }
            if config.structured_output is StructuredOutputMode.JSON_SCHEMA:
                body["response_format"] = {
                    "type": "json_schema", "json_schema": {"name": "prima_response", "schema": request.response_schema},
                }
            elif config.structured_output is StructuredOutputMode.JSON_OBJECT:
                body["response_format"] = {"type": "json_object"}
            data = json.dumps(body).encode()
            # UTF-8 bytes bound the submitted text tokens. Reserve headroom for the hosted chat template.
            upper_bound = len(data) + config.max_output_tokens + 2048
            ledger = Ledger(Path(os.environ["PRIMA_PHASE6_GROQ_LEDGER"]))
            deadline = time.monotonic() + config.timeout_seconds
            for attempt in range(2):
                reservation = ledger.reserve(trial, upper_bound)
                if reservation is None:
                    self.exhausted = True
                    raise ProviderError("The Phase 6 Groq token budget would be exceeded.")
                headers = {
                    "Authorization": f'Bearer {os.environ["PRIMA_PHASE6_GROQ_KEY"]}',
                    "Content-Type": "application/json",
                }
                try:
                    response = httpx.post(
                        ENDPOINT, content=data, headers=headers,
                        timeout=max(0.1, deadline - time.monotonic()),
                    )
                    if not response.is_success:
                        if response.status_code in {401, 403, 404, 429}:
                            ledger.settle(reservation, 0, f"http_{response.status_code}", response.headers.get("x-request-id"))
                        wait = float(response.headers.get("Retry-After", "0")) if response.status_code == 429 else 0
                        if attempt == 0 and 0 < wait < deadline - time.monotonic() - 2:
                            time.sleep(wait + 0.25)
                            continue
                        raise ProviderError(f"Groq returned HTTP {response.status_code}.")
                    raw = response.json()
                except (httpx.RequestError, ValueError) as exc:
                    raise ProviderError(f"Groq response unavailable ({type(exc).__name__}).") from exc
                actual = raw.get("usage", {}).get("total_tokens")
                if type(actual) is not int or not 0 < actual <= upper_bound:
                    if type(actual) is int and actual > upper_bound:
                        ledger.settle(reservation, actual, "above_reservation", raw.get("id"))
                    self.exhausted = True
                    raise ProviderError("Groq token usage did not reconcile with the reservation.")
                ledger.settle(reservation, actual, "metered", raw.get("id"))
                # The pinned adapters share scalar usage but differ on nested provider diagnostics.
                raw["usage"] = {key: value for key, value in raw["usage"].items() if type(value) is int and value >= 0}
                reply = parse_openai_response(raw)
                reply.provider = self.name
                return reply
            raise ProviderError("Groq rate limit retries were exhausted.")

    return GroqReader()
