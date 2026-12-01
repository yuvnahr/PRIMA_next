from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from benchmarks.common.interfaces import Conversation, ConversationQuestion, ConversationTurn
from config.frozen_json import fingerprint
from evaluation.experiments.phase4_reader import (
    CONTEXT,
    CONTROLS,
    DATASET_SHA,
    DIGEST,
    ENCODERS,
    ENCODING_FILE_SHA256,
    MODEL,
    _cases,
    _http,
    _preflight,
    _resident,
    replay,
)

CAPS = {
    "seconds_per_example": 30, "seconds_per_call": 15, "evidence_tokens_per_call": 1024,
    "input_tokens_per_call": 2048, "output_tokens_per_call": 128,
    "calls_per_example_including_retries": 2, "compute_threads": 2,
}


@pytest.fixture
def tokenizer() -> Tokenizer:
    unknown = "?"
    instance = Tokenizer(models.WordLevel({unknown: 0}, unk_token=unknown))
    instance.pre_tokenizer = pre_tokenizers.Whitespace()
    return instance


@pytest.fixture
def case() -> dict[str, Any]:
    pool = [f"case:{i}" for i in range(6)]
    return {"id": "case:query", "conversation": "case", "question": "Which item was mentioned?",
            "reference": "kept-out-of-request", "category": "4", "gold": [pool[-1]],
            "turns": {key: {"speaker": "Alex", "text": f"Turn {i}"} for i, key in enumerate(pool)},
            "arms": {"indexed": {"candidate_ids": pool, "supplied_ids": pool[:5]}}}


def fake(*answers: dict[str, Any], model: str = MODEL) -> tuple[Callable[..., dict[str, Any]], list[dict[str, Any]]]:
    observed: list[dict[str, Any]] = []

    def call(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        assert 0 < timeout <= 15
        observed.append(payload)
        return {"model": model, "done": True, "response": json.dumps(answers[len(observed) - 1]),
                "prompt_eval_count": 100, "eval_count": 20}

    return call, observed


def test_matched_qwen_reader_reranks_only_the_frozen_pool(case: dict[str, Any], tokenizer: Tokenizer) -> None:
    call, observed = fake({"top": [5]}, {"answer": "kept-out-of-request", "citations": ["case:5"], "abstain": False})
    row = replay(case, "indexed_qwen", tokenizer, CAPS, call)
    assert row["status"] == "ok" and row["official_score"] == 1
    assert row["retrieval"]["candidate_ids"] == ["case:5", "case:0", "case:1", "case:2", "case:3", "case:4"]
    assert row["retrieval"]["supplied_ids"] == row["retrieval"]["candidate_ids"][:5]
    assert row["retrieval"]["context_tokens"] > 0
    assert len(row["usage"]) == 2
    assert all(payload["model"] == MODEL and payload["options"]["num_ctx"] == CONTEXT for payload in observed)
    assert all(payload["think"] is False and "num_gpu" not in payload["options"] for payload in observed)
    assert "kept-out-of-request" not in json.dumps(observed)


def test_combined_arm_uses_the_hybrid_pool(case: dict[str, Any], tokenizer: Tokenizer) -> None:
    candidate_ids = ["case:3", "case:2", "case:1"]
    case["arms"]["indexed_hybrid"] = {"candidate_ids": candidate_ids, "supplied_ids": candidate_ids}
    call, _ = fake({"top": [2]}, {"answer": "item", "citations": ["case:1"], "abstain": False})
    row = replay(case, "hybrid_qwen", tokenizer, CAPS, call)
    assert row["status"] == "ok"
    assert row["retrieval"]["candidate_ids"] == ["case:1", "case:3", "case:2"]


@pytest.mark.parametrize("encoder_arm", ["minilm", "qwen"])
def test_hybrid_pool_checks_the_pinned_embedding_representation(case: dict[str, Any], encoder_arm: str) -> None:
    identifier, revision, width, pooling, _ = ENCODERS[encoder_arm]
    representation = {"snapshot": {"model_identifier": identifier, "revision": revision},
                      "dimension": width, "pooling": pooling, "context_tokenizer": {"tokenizer_sha256": ENCODING_FILE_SHA256}}
    selection = {"identities": {"data": DATASET_SHA, "model": fingerprint(representation)},
                 "partitions": {"development": [case["id"]], "validation": [], "final": []},
                 "case_units": {case["id"]: "case"}}
    row = {**case, "arms": {arm: case["arms"]["indexed"] for arm in (*CONTROLS, "indexed_hybrid")}}
    report = {"rows": [[row]], "representation": representation,
              "builds": {"case": {"documents_sha256": fingerprint({key: value["text"] for key, value in case["turns"].items()})}}}
    history = Conversation("case", [ConversationTurn(value["speaker"], value["text"], key.split(":")[1])
                                    for key, value in case["turns"].items()],
                           [ConversationQuestion(case["question"], case["reference"], "query", case["category"])])
    assert _cases([history], selection, report, 1, "hybrid_qwen")[0]["id"] == case["id"]
    representation["dimension"] = width + 1
    selection["identities"]["model"] = fingerprint(representation)
    with pytest.raises(ValueError, match="pinned MiniLM or Qwen embedding"):
        _cases([history], selection, report, 1, "hybrid_qwen")


@pytest.mark.parametrize("indices", [[5, 5], [6], [-1], [True], [], list(range(6))])
def test_malformed_reranker_never_reaches_reader(indices: list[Any], case: dict[str, Any], tokenizer: Tokenizer) -> None:
    call, observed = fake({"top": indices})
    row = replay(case, "indexed_qwen", tokenizer, CAPS, call)
    assert row["status"] == "failed" and len(observed) == 1
    assert row["retrieval"]["candidate_ids"] == case["arms"]["indexed"]["candidate_ids"]


def test_reader_rejects_unsupplied_sources_and_unapproved_model(case: dict[str, Any], tokenizer: Tokenizer) -> None:
    answer = {"answer": "something", "abstain": False, "citations": ["case:5", "foreign:0"]}
    call, _ = fake(answer)
    row = replay(case, "indexed", tokenizer, CAPS, call)
    assert row["status"] == "failed" and row["invalid_citations"] == answer["citations"]
    impostor, _ = fake(answer, model="other")
    assert replay(case, "indexed", tokenizer, CAPS, impostor)["abort"] is True


def test_preflight_checks_kaggle_digest_and_gpu_before_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: list[str] = []
    size = 18_000_000_000
    tag = {"name": MODEL, "digest": DIGEST, "size": size, "details": {"quantization_level": "Q4_K_M"}}
    resident = {**tag, "size_vram": size, "context_length": CONTEXT}

    def local(_port: int, path: str, payload: None, _timeout: float) -> dict[str, Any]:
        observed.append(path)
        assert payload is None
        return {"/api/tags": {"models": [tag]}, "/api/ps": {"models": [resident]},
                "/api/version": {"version": "fixture"}}[path]

    def blocked_resources() -> dict[str, Any]:
        raise RuntimeError("Kaggle required")

    monkeypatch.setattr("evaluation.experiments.phase4_reader._http", local)
    monkeypatch.setattr("evaluation.experiments.phase4_reader._kaggle_resources", blocked_resources)
    with pytest.raises(RuntimeError, match="Kaggle"):
        _preflight(11434)
    assert observed == []
    monkeypatch.setattr("evaluation.experiments.phase4_reader._kaggle_resources", lambda: {})
    assert _preflight(11434)["transport"] == "kaggle-loopback"
    assert observed == ["/api/tags", "/api/ps", "/api/version"]
    resident["size_vram"] = size - 1
    with pytest.raises(RuntimeError, match="fully GPU-resident"):
        _resident(11434, 5)
    tag["digest"] = "wrong"
    with pytest.raises(ValueError, match="digest"):
        _preflight(11434)
    assert observed[-1] == "/api/tags"


def test_reader_transport_stays_on_loopback_when_provider_settings_point_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, int, str]] = []

    class Connection:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            self.host = host
            self.port = port
            assert timeout == 1

        def request(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> None:
            assert method == "POST" and json.loads(body)["model"] == MODEL
            assert headers == {"Content-Type": "application/json"}
            captured.append((self.host, self.port, path))

        def getresponse(self) -> Any:
            class Response:
                status = 200

                def read(self, limit: int) -> bytes:
                    return b'{"done":true}'

            return Response()

        def close(self) -> None:
            pass

    monkeypatch.setenv("DEFAULT_PROVIDER", "groq")
    monkeypatch.setattr("evaluation.experiments.phase4_reader.HTTPConnection", Connection)
    assert _http(11434, "/api/generate", {"model": MODEL}, 1) == {"done": True}
    assert captured == [("127.0.0.1", 11434, "/api/generate")]
