"""Freeze inputs and run paired families in clean, pinned checkouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from benchmarks.common.artifacts import atomic_write_json

from .cases import PILOT, split
from .groq_reader import LIMIT, MODEL, Ledger

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/codex/dev-improvements-1/phase-6"
WORKER = Path(__file__).with_name("runtime_worker.py")
BATCH_WORKER = Path(__file__).with_name("runtime_batch.py")
GROQ_LEDGER = EVIDENCE / "groq-usage.sqlite3"
OLLAMA = "http://127.0.0.1:11434"
PINS = {
    "dev": ("ddbbe3b369a695ff4a82651208438d09e86a5c6a", "1702a46bd6d6c67d962a71d84ce1f8655121907d"),
    "dev-improvements-1": ("09536373fac519f2aab720b9ec4320dd4ef98478", "a285b81d9cfcf014e4501e746489f1ce37782dd7"),
    "phase5-repair": ("ed9339f22943163fd2488907be6755ca50cdf17f", "50297a2a61f5e101bd779e6c20adf95a1a31cce6"),
}
SETTINGS = {
    "model": "qwen3.5:4b",
    "digest": "2a654d98e6fba55d452b7043684e9b57a947e393bbffa62485a7aac05ee4eefd",
    "endpoint": OLLAMA,
    "seed": 62839, "context_window": 4096, "max_output_tokens": 96, "provider_timeout_seconds": 60,
    "options": {"max_llm_calls": 4, "time_budget_seconds": 65, "answer_reserve_seconds": 10},
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write((json.dumps(value, ensure_ascii=True, indent=2) + "\n").encode())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(directory, *args):
    return subprocess.check_output(("git", "-C", str(directory), *args), text=True).strip()


def arms():
    isolation = Path((EVIDENCE.parent / "phase-5-5/local-isolation.txt").read_text().strip())
    return [
        {"name": name, "commit": PINS[name][0], "tree": PINS[name][1], "checkout": str(checkout)}
        for name, checkout in zip(PINS, (EVIDENCE / "checkouts/dev", EVIDENCE / "checkouts/candidate", isolation / "phase5"), strict=True)
    ]


def endpoint(value):
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.netloc != f"127.0.0.1:{parsed.port}" or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("A loopback Ollama URL with an explicit port is required")
    return value


def installed_models(url):
    with urllib.request.urlopen(endpoint(url) + "/api/tags", timeout=5) as response:
        return {model["name"]: model["digest"] for model in json.load(response)["models"]}


def freeze(out, items, *, study, gates=None, settings=SETTINGS, selected_arms=None):
    inputs, rubrics = split(items)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "inputs.json", inputs)
    write(out / "rubrics.json", rubrics)
    write(out / "plan.json", {
        "study": study, "families": len(inputs), "input_sha256": sha(out / "inputs.json"),
        "rubric_sha256": sha(out / "rubrics.json"), "worker_sha256": sha(WORKER),
        "groq_reader_sha256": sha(Path(__file__).with_name("groq_reader.py")),
        "batch_worker_sha256": sha(BATCH_WORKER) if study == "scored" else None,
        "arms": arms() if selected_arms is None else selected_arms, "reader": settings, "gates": gates,
    })


def independence(items):
    def tokens(text):
        return tuple(re.findall(r"\w+", text.casefold()))

    def phrases(words):
        return {words[i:i + 3] for i in range(len(words) - 2)}

    candidate = set()
    for family, _ in items:
        for turn in family["turns"]:
            words = tokens(turn["text"])
            if words in candidate:
                raise ValueError(f'Duplicate Phase 6 turn in {family["id"]}')
            candidate.add(words)
    fingerprints = {words: phrases(words) for words in candidate if len(words) >= 8}
    inputs = sorted((EVIDENCE.parent / "phase-5-5").rglob("*inputs*.json"))
    if not inputs:
        raise ValueError("Phase 5.5 input manifests are unavailable for overlap screening")
    files = {}
    for path in inputs:
        files[str(path.relative_to(EVIDENCE.parent))] = sha(path)
        pending = [read(path)]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
            elif isinstance(value, str):
                words = tokens(value)
                if words in candidate:
                    raise ValueError(f"Exact older input match in {path}")
                if 8 <= len(words) <= 45:
                    other = phrases(words)
                    if any(len(grams & other) / len(grams | other) >= 0.80 for grams in fingerprints.values()):
                        raise ValueError(f"Near-duplicate older input in {path}")
    return {"inputs_screened": files, "phase6_turns": len(candidate), "three_word_jaccard_threshold": 0.80}


def freeze_scored(out, pilot):
    from .scored_cases import SCORED

    plan = read(pilot / "plan.json")
    preflight(pilot, plan)
    pilot_inputs = read(pilot / "inputs.json")
    if plan["study"] != "pilot" or len(pilot_inputs) != 12:
        raise ValueError("The study requires the twelve-family pilot")
    receipts = [
        read(pilot / "raw" / arm["name"] / f'{case["id"]}.json')
        for case in pilot_inputs for arm in plan["arms"]
    ]
    expected_trials = len(pilot_inputs) * len(plan["arms"])
    if len(receipts) != expected_trials or any(
        row.get("error") or not row["turns"] for row in receipts
    ):
        raise ValueError("The pilot did not exercise every runtime successfully")
    if not all(
        any(turn["response"]["diagnostics"].get("model_usage", {}).get("total_tokens", 0) > 0
            for row in receipts if row["arm"] == arm["name"] for turn in row["turns"])
        for arm in plan["arms"]
    ):
        raise ValueError("Pilot lacks live generation receipts for an arm")
    seconds_per_family = sum(row["wall_seconds"] for row in receipts) / len(pilot_inputs)
    wall_cap = 10800
    groups = {}
    for item in SCORED:
        groups.setdefault(item[1]["category"], []).append(item)
    candidate_sizes = [5, 4, 3, 2]
    per_group = next((size for size in candidate_sizes if len(groups) * size * seconds_per_family * 1.2 <= wall_cap), None)
    if per_group is None:
        raise ValueError("The measured pilot cost exceeds the local wall budget for a balanced scored study")
    selected = []
    for category, group in groups.items():
        for index, (body, rubric) in enumerate(group[:per_group]):
            # Keep live capture represented in each memory category while loading
            # other histories through the runtime's zero-generation replay route.
            replay = index >= 1 or category in {"stale procedure", "permissions", "partial failure"}
            if replay:
                body = {
                    **body,
                    "turns": [{**turn, "kind": "historical_replay"} for turn in body["turns"][:-1]] + body["turns"][-1:],
                }
            selected.append((body, rubric))
    gate = {
        "minimum_gain_pp": 5, "paired_interval_lower_bound_must_exceed": 0, "new_critical_failures": 0,
        "token_ratio_cap": 1.30, "model_call_ratio_cap": 1.25, "p95_latency_ratio_cap": 1.50,
        "all_arms_wall_seconds_cap": wall_cap, "pilot_plan_sha256": sha(pilot / "plan.json"),
        "pilot_seconds_per_family_across_arms": round(seconds_per_family, 3),
        "estimated_wall_seconds_with_headroom": round(seconds_per_family * len(selected) * 1.2),
        "capture_design": "One live history per memory category. Remaining preceding turns use canonical historical replay; tool histories are replayed.",
        "family_order_seed": 51873,
        "precision": "Report a paired family-bootstrap 95% interval. A 60-family cohort can detect large effects and may be inconclusive at +5 pp.",
        "independence": independence(PILOT + SCORED),
    }
    random.Random(gate["family_order_seed"]).shuffle(selected)
    freeze(out, selected, study="scored", gates=gate, settings=plan["reader"])


def compact_pilot(out, previous):
    plan = read(previous / "plan.json")
    preflight(previous, plan)
    started = {path.stem for path in (previous / "readers").glob("*.json")}
    prior_families = read(previous / "inputs.json")
    prior_rubrics = read(previous / "rubrics.json")
    items = [
        (body if body["id"] in started else {
            **body,
            "turns": [{**turn, "kind": "historical_replay"} for turn in body["turns"][:-1]] + body["turns"][-1:],
        }, rubric)
        for body, rubric in zip(prior_families, prior_rubrics, strict=True)
    ]
    inherited = sorted(previous.glob("raw/*/*.json")) + sorted(previous.glob("readers/*.json"))
    if any(path.stem not in started for path in inherited):
        raise ValueError("Pilot receipts must belong to a frozen reader assignment")
    freeze(out, items, study="pilot", settings=plan["reader"], selected_arms=plan["arms"], gates={
        "reason": "Use zero-generation historical replay for unopened histories to preserve the 200,000-token Groq budget.",
        "original_plan_sha256": sha(previous / "plan.json"),
        "inherited": {path.relative_to(previous).as_posix(): sha(path) for path in inherited},
    })
    for path in inherited:
        destination = out / path.relative_to(previous)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def freeze_admission(out, pilot):
    plan = read(pilot / "plan.json")
    preflight(pilot, plan)
    control = next(arm for arm in plan["arms"] if arm["name"] == "phase5-repair")
    opt_in = {
        **control, "name": "phase5-repair-source-admission",
        "runtime_environment": {"PRIMA_ADMISSION_POLICY": "source_factual_candidate"},
    }
    # Both arms use the public replay route because only that route uses this option.
    cases = [
        ({**body, "turns": [{**item, "kind": "historical_replay"} for item in body["turns"][:-1]] + body["turns"][-1:]}, rubric)
        for body, rubric in PILOT if rubric["category"] in {"changed preference", "time-bound fact", "multi-source answer", "restart"}
    ]
    freeze(out, cases, study="opt-in-admission", settings=plan["reader"], selected_arms=[control, opt_in])


def preflight(out, plan):
    for name, expected in (("inputs", plan["input_sha256"]), ("rubrics", plan["rubric_sha256"])):
        if sha(out / f"{name}.json") != expected:
            raise ValueError(f"Frozen {name} changed")
    if sha(WORKER) != plan["worker_sha256"]:
        raise ValueError("Worker changed since freeze")
    if plan.get("groq_reader_sha256") and sha(Path(__file__).with_name("groq_reader.py")) != plan["groq_reader_sha256"]:
        raise ValueError("Groq adapter changed since freeze")
    if plan.get("batch_worker_sha256") and sha(BATCH_WORKER) != plan["batch_worker_sha256"]:
        raise ValueError("Batch worker changed since freeze")
    for arm in plan["arms"]:
        checkout = Path(arm["checkout"])
        if git(checkout, "rev-parse", "HEAD", "HEAD^{tree}").splitlines() != [arm["commit"], arm["tree"]]:
            raise ValueError(f"Source drift in {checkout}")
        if git(checkout, "status", "--porcelain"):
            raise ValueError(f"Dirty comparison checkout {checkout}")
    reader = plan["reader"].get("fallback", plan["reader"])
    if installed_models(reader.get("endpoint", OLLAMA)).get(reader["model"]) != reader["digest"]:
        raise ValueError("The frozen reader is unavailable or has a changed digest")


class BatchWorker:
    def __init__(self, arm, env, log):
        checkout = arm["checkout"]
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as stderr:
            self.process = subprocess.Popen(
                (sys.executable, str(BATCH_WORKER), checkout), cwd=checkout, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
            )
        self.lines = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put("")

    def call(self, payload, directory, timeout):
        try:
            self.process.stdin.write(json.dumps({**payload, "directory": str(directory)}) + "\n")
            self.process.stdin.flush()
            line = self.lines.get(timeout=timeout)
            if line:
                return json.loads(line)
        except (BrokenPipeError, Empty, json.JSONDecodeError):
            self.close()
        return {"error": "The branch worker exited or timed out before recording the trial"}

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.process.stdin.close()
        self.reader.join(timeout=5)
        self.process.stdout.close()


def trial(family, settings, arm, work, env, batch=None):
    turns = family["turns"]
    restart = next((index for index, turn in enumerate(turns) if turn.get("restart")), None)
    ranges = [(0, len(turns))] if restart is None else [(0, restart), (restart, len(turns))]
    processes, results = [], []
    for start, end in ranges:
        payload = {
            "family": {**family, "turns": turns[start:end]}, "settings": settings, "arm": arm,
            "offset": start, "persistent": restart is not None,
        }
        timeout = max(120, 75 * (end - start))
        try:
            if batch is not None and restart is None:
                result = batch.call(payload, work, timeout)
            else:
                child = subprocess.run(
                    (sys.executable, str(WORKER), arm["checkout"], str(work)), cwd=arm["checkout"],
                    input=json.dumps(payload), encoding="utf-8", errors="replace", capture_output=True, env=env,
                    timeout=timeout,
                )
                result = json.loads(child.stdout.splitlines()[-1]) if child.returncode == 0 else {"error": f"worker exit {child.returncode}"}
                result["stderr"] = child.stderr
        except (subprocess.TimeoutExpired, IndexError, json.JSONDecodeError) as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        results.extend(result.pop("turns", []))
        processes.append(result)
        if result.get("error"):
            break
    return {
        "turns": results, "processes": processes, "error": processes[-1].get("error"),
        "groq_exhausted": any(process.get("groq_exhausted") for process in processes),
    }


def groq_environment():
    from dotenv import dotenv_values

    config = dotenv_values(ROOT / ".env")
    key = config.get("GROQ_API_KEY")
    url = (config.get("GROQ_URL") or "").rstrip("/")
    if not key or url not in {"https://api.groq.com", "https://api.groq.com/openai", "https://api.groq.com/openai/v1"}:
        raise ValueError("Expected the configured Groq key and official Groq endpoint in .env")
    return {"PRIMA_PHASE6_GROQ_KEY": key, "PRIMA_PHASE6_GROQ_LEDGER": str(GROQ_LEDGER)}


def run(out, only=None):
    plan = read(out / "plan.json")
    preflight(out, plan)
    cases = read(out / "inputs.json")
    env = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("PRIMA_", "PYTHON", "LANGFUSE", "OLLAMA", "DEFAULT_", "GROQ"))
    }
    env.update(
        PYTHONDONTWRITEBYTECODE="1", OLLAMA_URL=plan["reader"].get("endpoint", OLLAMA),
        ANONYMIZED_TELEMETRY="FALSE", NO_PROXY="localhost,127.0.0.1",
    )
    hosted = plan["reader"].get("provider") == "groq"
    if hosted:
        env.update(groq_environment())
        ledger = Ledger(GROQ_LEDGER)
    default_reader = plan["reader"]
    workers = {}

    def run_pair(family, order, reader):
        identifier = family["id"]
        local_env = {**env, "OLLAMA_URL": reader.get("endpoint", OLLAMA)}
        for arm in order:
            name = arm["name"]
            receipt = out / "raw" / name / f"{identifier}.json"
            if receipt.exists():
                if read(receipt).get("groq_exhausted"):
                    return False
                continue
            work = out / "stores" / name / identifier
            started = time.perf_counter()
            if work.exists():
                work = work.with_name(f"{work.name}-{time.time_ns()}")
            batch = None
            if plan.get("batch_worker_sha256") and not any(turn.get("restart") for turn in family["turns"]):
                batch = workers.get(name)
                if batch is None or batch.process.poll() is not None:
                    batch = BatchWorker(arm, local_env, out / "worker-logs" / f"{name}.log")
                    workers[name] = batch
                    stack.callback(batch.close)
            result = trial(family, reader, arm, work, local_env, batch)
            atomic_write_json(receipt, {
                "id": identifier, "arm": name, "commit": arm["commit"], "tree": arm["tree"],
                "reader": {key: reader[key] for key in ("model", "provider", "digest") if key in reader},
                "wall_seconds": round(time.perf_counter() - started, 6), **result,
            })
            print(f'{identifier} {name} {reader["model"]} {len(result["turns"])}/{len(family["turns"])} turns '
                  f'{time.perf_counter() - started:.1f}s {result.get("error") or ""}', flush=True)
            if result["groq_exhausted"]:
                return False
        return True

    rng = random.Random(plan["reader"]["seed"])
    with ExitStack() as stack:
        for family in cases:
            identifier = family["id"]
            order = rng.sample(plan["arms"], len(plan["arms"]))
            if only is not None and identifier != only:
                continue
            reader = default_reader
            if hosted:
                assignment = out / "readers" / f"{identifier}.json"
                if not assignment.exists():
                    selected = "groq" if ledger.remaining() >= 14000 else "ollama"
                    write(assignment, {"provider": selected, "groq_remaining_before_family": ledger.remaining()})
                if read(assignment)["provider"] == "ollama":
                    reader = default_reader["fallback"]
            if run_pair(family, order, reader):
                continue
            for arm in order:
                receipt = out / "raw" / arm["name"] / f"{identifier}.json"
                if receipt.exists():
                    archive = out / "groq-interrupted" / arm["name"] / receipt.name
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    receipt.rename(archive)
            atomic_write_json(assignment, {"provider": "ollama", "reason": "in-flight Groq budget guard"})
            run_pair(family, order, default_reader["fallback"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-pilot", "freeze-groq", "compact-pilot", "freeze-scored", "freeze-admission", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--only", help="Run one existing family by opaque ID")
    parser.add_argument("--model", default=SETTINGS["model"], help="Installed Ollama model to pin for the pilot")
    parser.add_argument("--endpoint", default=OLLAMA, help="Loopback Ollama endpoint to pin for the pilot")
    parser.add_argument("--pilot", type=Path, help="Completed pilot directory used to freeze the scored study")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command in {"freeze-pilot", "freeze-groq"}:
        models = installed_models(args.endpoint)
        settings = {**SETTINGS, "model": args.model, "digest": models[args.model], "endpoint": args.endpoint}
        if args.command == "freeze-groq":
            groq_environment()
            settings = {
                **settings, "provider": "groq", "model": MODEL, "digest": None,
                "max_output_tokens": 192, "provider_timeout_seconds": 45,
                "groq_token_limit": LIMIT, "fallback": settings,
            }
        freeze(directory, PILOT, study="pilot", settings=settings)
    elif args.command in {"compact-pilot", "freeze-scored", "freeze-admission"}:
        if args.pilot is None:
            parser.error("--pilot is required")
        freezer = {"compact-pilot": compact_pilot, "freeze-scored": freeze_scored, "freeze-admission": freeze_admission}[args.command]
        freezer(directory, args.pilot.resolve())
    else:
        run(directory, args.only)


if __name__ == "__main__":
    main()
