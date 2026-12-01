"""Offline Phase 4 retrieval ladder on the exposed, frozen LoCoMo development IDs."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from benchmarks.common import atomic_write_json
from benchmarks.common.source_identity import require_reviewed_source, source_identity
from benchmarks.locomo.evaluate import paired_conversation_interval
from benchmarks.locomo.experiment import fingerprint
from benchmarks.locomo.loader import LoCoMoDataset
from benchmarks.locomo.retrieval_development import development_manifest
from config.frozen_json import fingerprint as identity_hash
from config.frozen_json import freeze_json, read_frozen_json
from evaluation.experiments.research_protocol import blind_order, freeze_selection
from memory.embedding_backend import model_snapshot
from memory.memory_note import MemoryNote, extract_dominant_context_chain
from memory.memory_repository import InMemoryMemoryRepository
from memory.memory_types import MemoryLevel, MemoryType
from memory.retrieval.hybrid_fusion import HybridFusion, HybridFusionConfig
from memory.retrieval.lexical_index import LexicalIndex
from memory.retrieval.query_analysis import QueryAnalyzer
from memory.retrieval.reranker import Reranker
from memory.retrieval.retrieval_request import RetrievalRequest
from memory.retrieval.retrieval_result import RetrievalResult
from memory.retrieval.sparse_strategy import SparseRetrievalStrategy

POOL, TOP, TOKENS, BATCH = 30, 5, 256, 16
ENCODERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
               384, "mean", ""),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
             1024, "lasttoken", "Instruct: Given a question, retrieve relevant dialogue passages that answer it.\nQuery: "),
}
CROSS = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
STAGED_ALLOW = ["*.json", "*.safetensors", "*.txt", "*LICENSE*"]
STAGED_IGNORE = ["onnx/*", "openvino/*", "rust_model*", "tf_model*"]
DATASET_SHA = "553cd5a15e25f2ceccc6ed185221eba645080c93e5b91087560a91aa5961f365"
CARD_SHA = "a2dfadcee1e2c0a956957974430cecb5ab88aedcd2196ee70378997543942969"
SEED = 20261127
READER = {"generation": "disabled", "context_tokenizer": ENCODERS["minilm"][1],
          "serialization": "source_id TAB speaker TAB raw_text LF", "budget": 1024,
          "full_history": "newest first, stop before first whole turn exceeding budget"}


class ResourceLimit:
    def __init__(self, *, rss_gib: int = 6) -> None:
        self.start = time.perf_counter()
        self.process = psutil.Process()
        self.peak_rss = 0
        self.encodings = 0
        self.rss_bytes = rss_gib * 2**30

    def check(self, encodings: int = 0) -> None:
        self.encodings += encodings
        mem = self.process.memory_info()
        self.peak_rss = max(self.peak_rss, mem.rss, getattr(mem, "peak_wset", 0))
        if self.peak_rss > self.rss_bytes or self.encodings > 100_000 or time.perf_counter() - self.start > 3600:
            raise RuntimeError("Retrieval arm exceeded its frozen time, RSS or encoding cap")


def _encoding(model: Any, texts: Sequence[str], prefix: str, width: int, limit: ResourceLimit) -> np.ndarray:
    batches = []
    for offset in range(0, len(texts), BATCH):
        batch = [prefix + text for text in texts[offset:offset + BATCH]]
        limit.check(len(batch))
        batches.append(model.encode(batch, prompt="", batch_size=BATCH, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False, precision="float32"))
        limit.check()
    if not batches:
        return np.empty((0, width), dtype=np.float32)
    output = np.concatenate(batches).astype(np.float32, copy=False)
    _check_vectors(output, len(texts), width)
    return output


def _check_vectors(vectors: np.ndarray, count: int, width: int) -> None:
    if (vectors.shape != (count, width) or vectors.dtype != np.dtype("float32")
            or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError("Learned vectors failed dimension, finite or L2 normalization validation")


def _index(directory: Path, model: Any, documents: dict[str, str],
           representation: dict[str, Any], width: int, limit: ResourceLimit) -> np.ndarray:
    ids = list(documents)
    identity = {"ids": ids, "documents": identity_hash(documents), "representation": representation}
    directory.mkdir()
    path = directory / "vectors.npy"
    vectors = _encoding(model, list(documents.values()), "", width, limit)
    with path.open("xb") as handle:
        np.save(handle, vectors, allow_pickle=False)
    if path.stat().st_size > 4 * 2**30:
        raise RuntimeError("Index exceeds the frozen disk cap")
    manifest = freeze_json(directory / "manifest.json", {**identity, "vectors_sha256": fingerprint(path)})
    return _reopen_index(directory, identity, manifest["fingerprint"], width)


def _reopen_index(directory: Path, identity: dict[str, Any], pin: str, width: int) -> np.ndarray:
    manifest = read_frozen_json(directory / "manifest.json", pin)
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("Stored index source or representation identity changed")
    path = directory / "vectors.npy"
    if fingerprint(path) != manifest["vectors_sha256"]:
        raise ValueError("Stored vector bytes failed validation")
    vectors = np.load(path, allow_pickle=False)
    _check_vectors(vectors, len(manifest["ids"]), width)
    return vectors


def _notes(conversation: Any) -> tuple[dict[str, MemoryNote], InMemoryMemoryRepository]:
    notes = {}
    repository = InMemoryMemoryRepository()
    for turn in conversation.turns:
        source_id = f"{conversation.id}:{turn.turn_id}"
        if source_id in notes:
            raise ValueError("Duplicate source turn identity")
        note = MemoryNote(source_id, MemoryType.EPISODIC, MemoryLevel.EPISODIC_EVENT, turn.text, (),
                          context={"source_turn_id": turn.turn_id, "source_conversation_id": conversation.id,
                                   "source_session_id": turn.session_id, "speaker": turn.speaker},
                          retrieval_metadata={"keywords": extract_dominant_context_chain(turn.text)})
        notes[source_id] = note
        repository.add(note)
    return notes, repository


def _results(scores: Sequence[tuple[str, float]], notes: dict[str, MemoryNote], name: str) -> list[RetrievalResult]:
    return [RetrievalResult(notes[key], score, {name: score}) for key, score in scores]


def _pack(ids: list[str], snippets: dict[str, str], tokenizer: Any) -> tuple[list[str], int]:
    supplied: list[str] = []
    text, tokens = "", 0
    for key in ids:
        next_text = text + snippets[key]
        next_tokens = len(tokenizer.encode(next_text, add_special_tokens=False, verbose=False))
        if next_tokens > READER["budget"]:
            break
        supplied.append(key)
        text, tokens = next_text, next_tokens
    return supplied, tokens


def _rankings(query: str, notes: dict[str, MemoryNote], repository: InMemoryMemoryRepository,
              index: LexicalIndex, vectors: np.ndarray, query_vector: np.ndarray, case_id: str,
              repeat: int) -> tuple[dict[str, list[str]], dict[str, float], dict[str, list[float]]]:
    analyzer = QueryAnalyzer()
    fusion = HybridFusion(HybridFusionConfig({"sparse": .3, "dense": .4}))
    ranks: dict[str, list[RetrievalResult]] = {}
    timings = {}
    for arm in blind_order(f"{case_id}:{repeat}", ["sparse", "indexed", "dense"]):
        started = time.perf_counter()
        if arm == "indexed":
            scores = index.rank(query, POOL)
            scale = max(1.0, scores[0][1]) if scores else 1.0
            rank = _results([(key, score / scale) for key, score in scores], notes, "sparse")
        elif arm == "sparse":
            analysis = analyzer.analyze(query)
            request = RetrievalRequest(query=query, top_k=POOL, analyzed_query=analysis,
                                       expanded_query=analyzer.expand(query, analysis))
            rank = SparseRetrievalStrategy().retrieve(request, repository)
        else:
            scores = list(zip(notes, map(float, (1 + vectors @ query_vector) / 2), strict=True))
            rank = _results(sorted(scores, key=lambda row: (-row[1], row[0]))[:POOL], notes, "dense")
        ranks[arm] = rank
        timings[arm] = (time.perf_counter() - started) * 1000
    for lexical in ("sparse", "indexed"):
        arm = f"{lexical}_hybrid"
        started = time.perf_counter()
        ranks[arm] = fusion.fuse({"sparse": ranks[lexical], "dense": ranks["dense"]}, top_k=POOL)
        timings[arm] = timings[lexical] + timings["dense"] + (time.perf_counter() - started) * 1000
    ids = {arm: [row.note.id for row in rank] for arm, rank in ranks.items()}
    for seed in (13, 37):
        rng = random.Random(f"{seed}:{case_id}")  # noqa: S311  # nosec B311
        ids[f"random_{seed}"] = rng.sample(list(notes), min(POOL, len(notes)))
    newest = list(reversed(notes))
    return ({**ids, "no_memory": [], "raw_recent": newest[:TOP], "full_history": newest}, timings,
            {arm: [row.score for row in rank] for arm, rank in ranks.items()})


def _scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in rows[0]["arms"]:
        arm_rows = [row["arms"][arm] for row in rows]
        gold_rows = [row for row in arm_rows if row["r5"] is not None]
        latencies = [row["ms"] for row in arm_rows if row["ms"] is not None]
        summary[arm] = {
            "selected": len(rows), "annotated_answerable": len(gold_rows), "answers_generated": 0,
            **{name: float(np.mean([row[name] for row in gold_rows])) for name in ("r5", "r30", "mrr", "ndcg", "supplied_recall")},
            "lookup_p50_ms": float(np.quantile(latencies, .50)) if latencies else None,
            "lookup_p95_ms": float(np.quantile(latencies, .95)) if latencies else None,
            "mean_context_tokens": float(np.mean([row["context_tokens"] for row in arm_rows])),
        }
        for name, subset in (("category", "category"), ("slice", "slices")):
            groups: dict[str, list[float]] = {}
            for row in rows:
                value = row["arms"][arm]["r5"]
                if value is None:
                    continue
                for key in [row[subset]] if name == "category" else row[subset]:
                    groups.setdefault(key, []).append(value)
            summary[arm][name] = {key: {"n": len(values), "r5": float(np.mean(values))} for key, values in groups.items()}
    return summary


def _measure(ids: list[str], supplied: list[str], gold: set[str], tokens: int, ms: float | None) -> dict[str, Any]:
    rank = next((position for position, key in enumerate(ids[:POOL], 1) if key in gold), None)
    discounts = [1 / np.log2(position + 2) for position in range(TOP)]
    return {"candidate_ids": ids[:POOL], "returned_ids": ids[:TOP], "supplied_ids": supplied,
            "context_tokens": tokens, "ms": ms, "r5": len(gold.intersection(ids[:TOP])) / len(gold) if gold else None,
            "r30": len(gold.intersection(ids[:POOL])) / len(gold) if gold else None,
            "mrr": (1 / rank if rank else 0.0) if gold else None,
            "ndcg": float(sum(value for key, value in zip(ids[:TOP], discounts, strict=False) if key in gold)
                          / sum(discounts[:len(gold)])) if gold else None,
            "supplied_recall": len(gold.intersection(supplied)) / len(gold) if gold else None}


def _pair(rows: list[dict[str, Any]], baseline: str, candidate: str) -> dict[str, Any] | None:
    pairs = [(row["id"], row["conversation"], row["arms"][baseline]["r5"], row["arms"][candidate]["r5"])
             for row in rows if row["arms"][baseline]["r5"] is not None]
    return paired_conversation_interval(pairs, samples=10_000, seed=SEED)


def _snapshot(args: argparse.Namespace) -> tuple[dict[str, Any], list[Any]]:
    if os.getenv("HF_HUB_OFFLINE") != "1" or os.getenv("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Set both offline environment variables to 1")
    root = Path(__file__).resolve().parents[2]
    source = source_identity(root)
    require_reviewed_source(source, args.commit, args.source_fingerprint)
    if fingerprint(args.cards) != CARD_SHA:
        raise ValueError("Card thresholds changed from the Phase 3 protocol")
    if fingerprint(args.dataset) != DATASET_SHA:
        raise ValueError("Wrong LoCoMo source bytes")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected = development_manifest(args.dataset)
    if manifest != expected:
        raise ValueError("Wrong frozen LoCoMo development selection")
    conversations = [item for item in LoCoMoDataset(args.dataset).conversations()
                     if item.id in manifest["development_conversation_ids"]]
    return manifest, conversations


def _model_files(identifier: str, revision: str, stage: Path | None = None) -> tuple[str, dict[str, Any]]:
    return model_snapshot(identifier, revision, cache_dir=stage, allow_patterns=STAGED_ALLOW if stage else None,
                          ignore_patterns=STAGED_IGNORE if stage else None)


def _selection(args: argparse.Namespace, manifest: dict[str, Any], model: dict[str, Any],
               reader: dict[str, Any] | None = None) -> dict[str, Any]:
    cases = {key: key.split(":", 1)[0] for key in manifest["selected_question_ids"]}
    return freeze_selection(args.output / "selection.json", cases,
                            {"development": list(cases), "validation": [], "final": []},
                            {"source": args.source_fingerprint, "commit": args.commit, "data": DATASET_SHA,
                             "model": identity_hash(model), "config": identity_hash({"reader": reader or READER, "cards": CARD_SHA}),
                             "scorer": "source-turn-membership-v1",
                             "lock": fingerprint(Path("requirements-win-py314.lock.txt"))},
                            {"pool": POOL, "top": TOP, "evidence_tokens": 1024, "embed_tokens": TOKENS,
                             "batch": BATCH, "threads": 2, "spend": 0, "remote_calls": 0, "seconds": 3600,
                             "rss_gib": 6, "disk_gib": 4, "encoding_operations": 100_000})


def _slices(query: str) -> list[str]:
    slices = ["query_contains_number"] if re.search(r"\d", query) else []
    if re.search(r"\b(?:what year|when|date|month|birthday)\b", query, re.I):
        slices.append("query_contains_date_cue")
    if re.search(r"\b(?:not|never|no|didn't)\b", query, re.I):
        slices.append("query_contains_negation")
    return slices


def _run_dense(args: argparse.Namespace, manifest: dict[str, Any], conversations: list[Any],
               tokenizer_identity: dict[str, Any], reader: dict[str, Any],
               pack: Callable[[list[str], dict[str, str]], tuple[list[str], int]]) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    limit = ResourceLimit()
    identifier, revision, width, pooling, instruction = ENCODERS[args.arm]
    path, snapshot = _model_files(identifier, revision, args.models if args.arm == "qwen" else None)
    representation = {"snapshot": snapshot, "document": "raw turn verbatim with no instruction",
                      "query": "verbatim with this prefix: " + instruction, "max_tokens": TOKENS,
                      "tokenizer_files": snapshot["files"], "truncation_side": "right",
                      "padding_side": "left" if args.arm == "qwen" else "right",
                      "pooling": pooling, "dtype": "float32", "norm": "l2", "dimension": width,
                      "context_tokenizer": tokenizer_identity}
    selection = _selection(args, manifest, representation, reader)
    torch.set_num_threads(2)
    started = time.perf_counter()
    model = SentenceTransformer(path, local_files_only=True, trust_remote_code=False, device="cpu",
                                model_kwargs={"dtype": torch.float32})
    model.max_seq_length = TOKENS
    model.tokenizer.truncation_side = representation["truncation_side"]
    model.tokenizer.padding_side = representation["padding_side"]
    actual_pooling = [module.pooling_mode for module in model if hasattr(module, "pooling_mode")]
    if (actual_pooling not in ([pooling], [(pooling,)], [[pooling]])
            or model.get_embedding_dimension() != width or model.max_seq_length != TOKENS
            or model.device.type != "cpu" or model.dtype != torch.float32):
        raise ValueError(f"Unexpected pooling or native dimension: {actual_pooling}")
    load_ms = (time.perf_counter() - started) * 1000
    limit.check()
    _run_dense_arms(args, manifest, conversations, model, width, instruction, representation, selection,
                    limit, load_ms, reader, pack)


def _run_dense_arms(args: argparse.Namespace, manifest: dict[str, Any], conversations: list[Any], model: Any, width: int,
                    instruction: str, representation: dict[str, Any], selection: dict[str, Any], limit: ResourceLimit,
                    load_ms: float, reader: dict[str, Any],
                    pack: Callable[[list[str], dict[str, str]], tuple[list[str], int]]) -> None:
    from evaluation.experiments.phase4_exact import learned_exact_screen

    rows: list[list[dict[str, Any]]] = [[], [], []]
    builds = {}
    selected = set(manifest["selected_question_ids"])
    for conversation in conversations:
        index_dir = args.output / conversation.id
        started = time.perf_counter()
        notes, repository = _notes(conversation)
        documents = {key: note.content for key, note in notes.items()}
        lexical = LexicalIndex(documents)
        lexical_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        vectors = _index(index_dir, model, documents, representation, width, limit)
        builds[conversation.id] = {"index_ms": (time.perf_counter() - started) * 1000,
                                   "lexical_and_note_build_ms": lexical_ms, "documents": len(documents),
                                   "documents_sha256": identity_hash(documents),
                                   "index_pin": read_frozen_json(index_dir / "manifest.json")["fingerprint"],
                                   "index_bytes": sum(file.stat().st_size for file in index_dir.iterdir())}
        snippets = {key: f"{key}\t{note.context['speaker']}\t{note.content}\n" for key, note in notes.items()}
        questions = [question for question in conversation.questions if f"{conversation.id}:{question.question_id}" in selected]
        for repeat, observations in enumerate(rows):
            for question in questions:
                key = f"{conversation.id}:{question.question_id}"
                query = question.question
                started = time.perf_counter()
                vector = _encoding(model, [query], instruction, width, limit)[0]
                embedding_ms = (time.perf_counter() - started) * 1000
                ranks, timings, scores = _rankings(query, notes, repository, lexical, vectors, vector, key, repeat)
                gold = {f"{conversation.id}:{turn}" for turn in question.evidence} if question.category != "5" else set()
                arms = {}
                for arm, ids in ranks.items():
                    supplied, tokens = pack(ids if arm == "full_history" else ids[:TOP], snippets)
                    ms = timings.get(arm)
                    if ms is not None and arm in {"dense", "sparse_hybrid", "indexed_hybrid"}:
                        ms += embedding_ms
                    arms[arm] = {**_measure(ids, supplied, gold, tokens, ms), "candidate_scores": scores.get(arm)}
                observations.append({"id": key, "conversation": conversation.id, "gold": sorted(gold), "arms": arms,
                                     "category": question.category, "slices": _slices(query), "embedding_ms": embedding_ms})
                limit.check()
        atomic_write_json(args.output / "checkpoint.json", {"builds": builds, "rows": rows})
    for observations in rows:
        if len(observations) != len(selected) or {row["id"] for row in observations} != selected:
            raise ValueError("Scheduled and observed IDs differ")
    started = time.perf_counter()
    exact = learned_exact_screen(model, width, instruction, limit)
    freeze_json(args.output / "report.json", {
        "reader": reader, "representation": representation, "selection": selection["fingerprint"],
        "source": args.source_fingerprint, "model_load_ms": load_ms, "generation_calls": 0,
        "builds": builds, "peak_rss_bytes": limit.peak_rss, "encoding_operations": limit.encodings,
        "wall_seconds": time.perf_counter() - limit.start, "rows": rows,
        "exact": exact, "exact_seconds": time.perf_counter() - started,
        "replicates": ["first pass in fresh process after each build", "warm 1", "warm 2"],
        "summaries": [_scores(observations) for observations in rows],
        "intervals": {f"{left}:{right}": _pair(rows[0], left, right) for left, right in (
            ("sparse", "indexed"), ("sparse", "dense"), ("sparse", "sparse_hybrid"),
            ("sparse_hybrid", "indexed_hybrid"), ("dense", "indexed_hybrid"))},
    })


def _rerank_parent(args: argparse.Namespace, manifest: dict[str, Any], reader: dict[str, Any]) -> dict[str, Any]:
    parent = read_frozen_json(args.parent, args.parent_pin)
    if parent["reader"] != reader:
        raise ValueError("Reranker pool must use the same reader budget")
    if args.parent_selection is None:
        if parent["source"] != args.source_fingerprint:
            raise ValueError("Reranker pool requires the same source or a pinned parent selection")
        return parent
    selection = read_frozen_json(args.parent_selection, parent["selection"])
    identities, caps = selection["identities"], selection["caps"]
    if (selection["partitions"] != {"development": manifest["selected_question_ids"], "validation": [], "final": []}
            or identities["source"] != parent["source"] or identities["data"] != DATASET_SHA
            or identities["model"] != identity_hash(parent["representation"])
            or identities["config"] != identity_hash({"reader": reader, "cards": CARD_SHA})
            or (caps["pool"], caps["top"], caps["evidence_tokens"]) != (POOL, TOP, 1024)):
        raise ValueError("Reranker pool selection differs from the frozen development protocol")
    return parent


def _run_rerank(args: argparse.Namespace, manifest: dict[str, Any], conversations: list[Any],
                tokenizer_identity: dict[str, Any], reader: dict[str, Any],
                pack: Callable[[list[str], dict[str, str]], tuple[list[str], int]]) -> None:
    import torch
    from sentence_transformers import CrossEncoder

    limit = ResourceLimit()
    parent = _rerank_parent(args, manifest, reader)
    path, snapshot = _model_files(*CROSS, args.models)
    representation = {"model": snapshot, "pool_snapshot": args.parent_pin, "pool_source": parent["source"],
                      "pool_selection": parent["selection"], "hybrid": args.hybrid,
                      "pair_tokens": TOKENS, "pair_batch": 8, "context_tokenizer": tokenizer_identity}
    selection = _selection(args, manifest, representation, reader)
    torch.set_num_threads(2)
    started = time.perf_counter()
    cross = Reranker(backend="cross_encoder", enabled=True, model_name=CROSS[0], revision=CROSS[1], batch_size=8,
                     model_loader=lambda _: CrossEncoder(path, max_length=TOKENS, trust_remote_code=False,
                                                         local_files_only=True, device="cpu"))
    cross.preflight()
    lexical = Reranker(backend="lexical_fallback", enabled=True)
    load_ms = (time.perf_counter() - started) * 1000
    units = {}
    for conversation in conversations:
        notes, _ = _notes(conversation)
        if parent["builds"][conversation.id]["documents_sha256"] != identity_hash({key: row.content for key, row in notes.items()}):
            raise ValueError("Reranker pool source bytes changed")
        units[conversation.id] = (notes, {f"{conversation.id}:{item.question_id}": item.question for item in conversation.questions})
    output = []
    for repeat in range(3):
        rows = []
        for row in parent["rows"][0]:
            key = row["id"]
            notes, queries = units[row["conversation"]]
            source = row["arms"][args.hybrid]
            candidates = source["candidate_ids"]
            if len(candidates) > POOL or len(candidates) != len(set(candidates)):
                raise ValueError("Malformed frozen reranker pool")
            original = _results(list(zip(candidates, source["candidate_scores"], strict=True)), notes, "hybrid")
            request = RetrievalRequest(queries[key])
            gold = set(row["gold"])
            arms = {"original": {**source, "ms": 0.0}}
            snippets = {item: f"{item}\t{notes[item].context['speaker']}\t{notes[item].content}\n" for item in candidates}
            for arm in blind_order(f"{key}:{repeat}", ["cross_encoder", "lexical"]):
                started = time.perf_counter()
                result = (cross if arm == "cross_encoder" else lexical).rerank(original, request)
                ms = (time.perf_counter() - started) * 1000
                ids = [item.note.id for item in result]
                if len(ids) != len(candidates) or set(ids) != set(candidates):
                    raise ValueError("Reranker changed candidate pool membership")
                supplied, count = pack(ids[:TOP], snippets)
                arms[arm] = {**_measure(ids, supplied, gold, count, ms), "pair_scores": len(ids)}
                limit.check(len(ids) if arm == "cross_encoder" else 0)
            rows.append({**row, "arms": arms})
        if sorted(row["id"] for row in rows) != sorted(manifest["selected_question_ids"]):
            raise ValueError("Reranker example identities differ")
        output.append(rows)
        atomic_write_json(args.output / "checkpoint.json", {"rows": output})
    pool_gold = [row for row in output[0] if row["arms"]["original"]["r30"]]
    conditional_r5 = {arm: float(np.mean([row["arms"][arm]["r5"] for row in pool_gold])) if pool_gold else None
                      for arm in ("original", "lexical", "cross_encoder")}
    freeze_json(args.output / "report.json", {"reader": reader, "representation": representation, "model_load_ms": load_ms,
        "selection": selection["fingerprint"], "source": args.source_fingerprint, "generation_calls": 0,
        "rows": output, "peak_rss_bytes": limit.peak_rss, "pair_encoding_operations": limit.encodings,
        "gold_in_pool_cases": len(pool_gold), "conditional_recall_at_five": conditional_r5,
        "wall_seconds": time.perf_counter() - limit.start, "summaries": [_scores(rows) for rows in output],
        "intervals": {f"{left}:{right}": _pair(output[0], left, right) for left, right in (
            ("original", "lexical"), ("original", "cross_encoder"), ("lexical", "cross_encoder"))}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "manifest", "cards", "output"):
        parser.add_argument("--" + argument, required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-fingerprint", required=True)
    parser.add_argument("--arm", required=True, choices=[*ENCODERS, "rerank"])
    parser.add_argument("--models", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--parent-pin")
    parser.add_argument("--parent-selection", type=Path)
    parser.add_argument("--hybrid", choices=["sparse_hybrid", "indexed_hybrid"])
    args = parser.parse_args()
    if args.arm == "rerank" and not (args.parent and args.parent_pin and args.hybrid):
        parser.error("Reranker requires an independently pinned pool report and declared hybrid arm")
    if args.arm == "qwen" and args.tokenizer is None:
        parser.error("The Qwen arm requires the pinned Qwen3.8 reader tokenizer")
    if args.arm == "rerank" and args.tokenizer is not None and args.parent_selection is None:
        parser.error("A Qwen-budget reranker requires the frozen parent selection")
    if args.output.exists():
        parser.error("Use a fresh output directory")
    manifest, conversations = _snapshot(args)
    reader, pack_evidence = READER, _pack
    if args.tokenizer is not None:
        from tokenizers import Tokenizer

        from evaluation.experiments.phase4_lexical import ENCODING_FILE_SHA256, SCOPE
        from evaluation.experiments.phase4_lexical import pack as qwen_pack

        if fingerprint(args.tokenizer) != ENCODING_FILE_SHA256:
            parser.error("Expected the pinned Qwen3.8 reader tokenizer")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer_identity = {"tokenizer_sha256": ENCODING_FILE_SHA256, "revision": SCOPE["tokenizer_revision"]}
        reader, pack_evidence = SCOPE, qwen_pack
    else:
        from transformers import AutoTokenizer

        path, tokenizer_identity = model_snapshot(*ENCODERS["minilm"][:2])
        tokenizer = AutoTokenizer.from_pretrained(path, revision=tokenizer_identity["revision"],
                                                  local_files_only=True, trust_remote_code=False)
    runner = _run_rerank if args.arm == "rerank" else _run_dense
    runner(args, manifest, conversations, tokenizer_identity, reader, lambda ids, snippets: pack_evidence(ids, snippets, tokenizer))


if __name__ == "__main__":
    main()
