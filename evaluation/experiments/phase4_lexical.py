"""Model-free Phase 4 retrieval with the pinned Qwen reader token budget."""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from benchmarks.common import atomic_write_json
from benchmarks.common.interfaces import Conversation, ConversationTurn
from benchmarks.locomo.experiment import fingerprint
from config.frozen_json import fingerprint as identity_hash
from config.frozen_json import freeze_json
from evaluation.experiments.phase4_exact import CASES
from evaluation.experiments.phase4_retrieval import (
    CARD_SHA,
    DATASET_SHA,
    POOL,
    TOP,
    ResourceLimit,
    _measure,
    _notes,
    _pair,
    _scores,
    _slices,
    _snapshot,
)
from evaluation.experiments.research_protocol import blind_order, freeze_selection
from memory.memory_note import MemoryNote
from memory.memory_repository import InMemoryMemoryRepository
from memory.retrieval.lexical_index import LexicalIndex
from memory.retrieval.query_analysis import QueryAnalyzer
from memory.retrieval.reranker import Reranker
from memory.retrieval.retrieval_request import RetrievalRequest
from memory.retrieval.retrieval_result import RetrievalResult
from memory.retrieval.sparse_strategy import SparseRetrievalStrategy

READER_MODEL = "qwen3.8:27b"
READER_DIGEST = "aaee06c39dcf2437cde036998d960e1fc1494b8191be7cc9657d01e509097813"
ENCODING_FILE_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
ENCODING_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SCOPE = {"reader": READER_MODEL, "reader_digest": READER_DIGEST, "provider": "kaggle_ollama_loopback",
         "generation": "disabled for this retrieval-only experiment", "evidence_tokens": 1024,
         "tokenizer_revision": ENCODING_REVISION, "tokenizer_sha256": ENCODING_FILE_SHA256,
         "serialization": "source_id TAB speaker TAB raw_text LF",
         "full_history": "newest first, stop before first whole turn exceeding budget"}


def rank(query: str, notes: dict[str, MemoryNote], repository: InMemoryMemoryRepository,
         index: LexicalIndex, case_id: str, repeat: int) -> tuple[dict[str, list[str]], dict[str, float]]:
    request = RetrievalRequest(query, top_k=POOL)
    analyzer = QueryAnalyzer()
    ranked: dict[str, list[RetrievalResult]] = {}
    elapsed = {}
    for arm in blind_order(f"{case_id}:{repeat}", ["sparse", "indexed"]):
        started = time.perf_counter()
        if arm == "indexed":
            hits = index.rank(query, POOL)
            scale = max(1.0, hits[0][1]) if hits else 1.0
            ranked[arm] = [RetrievalResult(notes[key], score / scale) for key, score in hits]
        else:
            analysis = analyzer.analyze(query)
            ranked[arm] = SparseRetrievalStrategy().retrieve(
                replace(request, analyzed_query=analysis, expanded_query=analyzer.expand(query, analysis)), repository)
        elapsed[arm] = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    ranked["lexical_reranked"] = Reranker(enabled=True, backend="lexical_fallback").rerank(ranked["indexed"], request)
    elapsed["rerank_added"] = (time.perf_counter() - started) * 1000
    elapsed["lexical_reranked"] = elapsed["indexed"] + elapsed["rerank_added"]
    ids = {arm: [row.note.id for row in rows] for arm, rows in ranked.items()}
    if set(ids["indexed"]) != set(ids["lexical_reranked"]):
        raise ValueError("Reranker changed the matched pool")
    for seed in (13, 37):
        rng = random.Random(f"{seed}:{case_id}")  # noqa: S311  # nosec B311
        ids[f"random_{seed}"] = rng.sample(list(notes), min(POOL, len(notes)))
    newest = list(reversed(notes))
    return {**ids, "no_memory": [], "raw_recent": newest[:TOP], "full_history": newest}, elapsed


def pack(ids: list[str], snippets: dict[str, str], tokenizer: Tokenizer) -> tuple[list[str], int]:
    selected: list[str] = []
    text, tokens = "", 0
    for key in ids:
        next_text = text + snippets[key]
        count = len(tokenizer.encode(next_text, add_special_tokens=False).ids)
        if count > SCOPE["evidence_tokens"]:
            break
        selected.append(key)
        text, tokens = next_text, count
    return selected, tokens


def exact_screen() -> dict[str, Any]:
    outcomes = {}
    for key, (query, support, distractors) in CASES.items():
        texts = [*distractors, support] if support else distractors
        notes, repository = _notes(Conversation(key, [ConversationTurn("Mira", line, str(i), "s1")
                                                       for i, line in enumerate(texts)]))
        ranks, timings = rank(query, notes, repository, LexicalIndex({k: row.content for k, row in notes.items()}), key, 0)
        gold = f"{key}:{len(texts) - 1}" if support else None
        if not gold and (ranks["sparse"] or ranks["indexed"]):
            raise ValueError("No-overlap fixture admitted lexical evidence")
        outcomes[key] = {"gold": gold, "ranks": ranks, "timings_ms": timings,
                         "top_five": {arm: gold in rows[:TOP] if gold else None for arm, rows in ranks.items()}}
    return outcomes


def run(args: argparse.Namespace) -> None:
    manifest, conversations = _snapshot(args)
    if fingerprint(args.tokenizer) != ENCODING_FILE_SHA256:
        raise ValueError("Qwen reader tokenizer bytes differ from the upstream pinned SHA")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cases = {key: key.split(":", 1)[0] for key in manifest["selected_question_ids"]}
    selection = freeze_selection(args.output / "selection.json", cases,
        {"development": list(cases), "validation": [], "final": []},
        {"source": args.source_fingerprint, "data": DATASET_SHA, "model": identity_hash(SCOPE),
         "config": identity_hash({"cards": CARD_SHA, "reader": SCOPE, "reranker_pool": "indexed"}),
         "scorer": "source-turn-membership-v1", "lock": fingerprint(Path("requirements-win-py314.lock.txt"))},
        {"pool": POOL, "top": TOP, "evidence_tokens": 1024, "spend": 0, "remote_calls": 0,
         "seconds": 3600, "rss_gib": 6, "disk_gib": 4, "generation_calls": 0})
    fixtures = exact_screen()
    limit = ResourceLimit()
    rows: list[list[dict[str, Any]]] = [[], [], []]
    builds = {}
    for conversation in conversations:
        started = time.perf_counter()
        notes, repository = _notes(conversation)
        raw = {key: note.content for key, note in notes.items()}
        note_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        index = LexicalIndex(raw)
        builds[conversation.id] = {"note_ms": note_ms, "index_ms": (time.perf_counter() - started) * 1000,
                                   "documents": len(raw), "documents_sha256": identity_hash(raw)}
        snippets = {key: f"{key}\t{note.context['speaker']}\t{note.content}\n" for key, note in notes.items()}
        for rep, observations in enumerate(rows):
            for question in conversation.questions:
                key = f"{conversation.id}:{question.question_id}"
                if key not in cases:
                    continue
                ranks, timings = rank(question.question, notes, repository, index, key, rep)
                gold = {f"{conversation.id}:{turn}" for turn in question.evidence} if question.category != "5" else set()
                arms = {}
                for arm, ids in ranks.items():
                    supplied, tokens = pack(ids if arm == "full_history" else ids[:TOP], snippets, tokenizer)
                    arms[arm] = _measure(ids, supplied, gold, tokens, timings.get(arm))
                observations.append({"id": key, "conversation": conversation.id, "gold": sorted(gold), "arms": arms,
                                     "category": question.category, "slices": _slices(question.question),
                                     "rerank_added_ms": timings["rerank_added"]})
                limit.check()
        atomic_write_json(args.output / "checkpoint.json", {"builds": builds, "rows": rows, "exact": fixtures})
    if any(len(items) != len(cases) or {row["id"] for row in items} != set(cases) for items in rows):
        raise ValueError("Scheduled and observed IDs differ")
    freeze_json(args.output / "report.json", {"reader": SCOPE, "source": args.source_fingerprint,
        "selection": selection["fingerprint"], "generation_calls": 0, "exact": fixtures, "builds": builds,
        "peak_rss_bytes": limit.peak_rss, "wall_seconds": time.perf_counter() - limit.start, "rows": rows,
        "summaries": [_scores(items) for items in rows],
        "rerank_added_p95_ms": [float(np.quantile([row["rerank_added_ms"] for row in items], .95)) for items in rows],
        "intervals": {"sparse:indexed": _pair(rows[0], "sparse", "indexed"),
                      "indexed:lexical_reranked": _pair(rows[0], "indexed", "lexical_reranked")}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "manifest", "cards", "output", "tokenizer"):
        parser.add_argument("--" + argument, required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-fingerprint", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    run(args)


if __name__ == "__main__":
    main()
