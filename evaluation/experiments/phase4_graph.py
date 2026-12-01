"""Compare degree and seeded PageRank over the same frozen LoCoMo development pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.common import atomic_write_json
from benchmarks.locomo.evaluate import paired_conversation_interval
from config.frozen_json import fingerprint, freeze_json, read_frozen_json
from evaluation.experiments.phase4_lexical import SCOPE
from evaluation.experiments.phase4_retrieval import ResourceLimit, _notes, _snapshot
from evaluation.experiments.research_protocol import freeze_selection
from memory.graph.graph_builder import GraphBuilder
from memory.graph.graph_repository import GraphRepository
from memory.memory_types import MemoryType
from memory.retrieval.structural_ranking import StructuralRanking

DESIGN = {
    "primary": "complete gold in top five, category 1 and at least two annotated turns",
    "pool": 30, "top_k": 5, "seed_count": 5, "max_nodes": 100, "max_adjacency_visits": 300,
    "max_edges": 300, "max_iterations": 20, "required_delta": .05, "contamination_delta": .01,
    "extra_p95_ms": 100, "reader": "disabled for this retrieval-only arm",
}


def _graph_hash(graph: GraphRepository) -> str:
    digest = hashlib.sha256()
    for key, node in sorted(graph.nodes.items()):
        digest.update(json.dumps([key, asdict(node)], sort_keys=True).encode() + b"\n")
    for key, edge in sorted(graph.edges.items()):
        digest.update(json.dumps([key, asdict(edge)], sort_keys=True).encode() + b"\n")
    return digest.hexdigest()


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    primary = [row for row in rows if row["primary"]]
    annotated = [row for row in rows if row["gold"]]
    pairs = {}
    for baseline in ("graph_off", "degree"):
        pairs[baseline] = paired_conversation_interval(
            [(row["id"], row["unit"], float(row["complete"][baseline]), float(row["complete"]["pagerank"]))
             for row in primary], samples=10_000, seed=20261127)
    return {
        "scheduled": len(rows), "primary_cases": [row["id"] for row in primary],
        "paired_primary": pairs, "caps_hit": sum(row["capped"] for row in rows),
        "nonconvergence": sum(not row["converged"] for row in rows),
        "max_visits": max(row["visits"] for row in rows),
        "p95_extra_ms": sorted(row["extra_ms"] for row in rows)[(95 * len(rows) - 1) // 100],
        "pool_membership_checks": len(rows),
        "unannotated_position_share": {arm: sum(len(set(row[arm][:5]) - set(row["gold"])) for row in annotated)
                                      / max(1, sum(len(row[arm][:5]) for row in annotated))
                                      for arm in ("graph_off", "degree", "pagerank")},
    }


def _compare(ranking: StructuralRanking, original: dict[str, Any], arm: str) -> dict[str, Any]:
    pool = original["arms"][arm]["candidate_ids"]
    gold = set(original["gold"])
    started = time.perf_counter()
    result = asdict(ranking.compare(pool))
    extra_ms = (time.perf_counter() - started) * 1000
    if any(len(result[name]) != len(pool) or set(result[name]) != set(pool)
           for name in ("graph_off", "degree", "pagerank")):
        raise ValueError("Graph changed candidate membership or returned an ineligible source")
    return {**result, "id": original["id"], "unit": original["conversation"], "gold": sorted(gold),
            "extra_ms": extra_ms, "primary": original["category"] == "1" and len(gold) >= 2,
            "complete": {name: gold.issubset(result[name][:5]) for name in ("graph_off", "degree", "pagerank")}}


def run(args: argparse.Namespace) -> None:
    manifest, conversations = _snapshot(args)
    parent = read_frozen_json(args.pool_report, args.pool_pin)
    if parent.get("reader") != SCOPE or parent.get("generation_calls") != 0:
        raise ValueError("The graph pool must use the frozen Qwen evidence scope without generation")
    if args.pool_selection is None:
        if parent.get("source") != args.source_fingerprint:
            raise ValueError("A different graph-pool source requires its frozen selection")
    else:
        receipt = read_frozen_json(args.pool_selection, parent["selection"])
        identities = receipt["identities"]
        representation = parent["representation"]
        if (representation.get("hybrid") != "indexed_hybrid" or identities["source"] != parent["source"]
                or identities["data"] != manifest["dataset_sha256"] or identities["model"] != fingerprint(representation)
                or receipt["partitions"] != {"development": manifest["selected_question_ids"], "validation": [], "final": []}):
            raise ValueError("The graph pool must match the frozen E5 indexed-hybrid selection")
    parent_rows = parent["rows"][0]
    expected = set(manifest["selected_question_ids"])
    if len(parent_rows) != len(expected) or {row["id"] for row in parent_rows} != expected:
        raise ValueError("Graph source and pool question identities differ")
    cases = {row["id"]: row["conversation"] for row in parent_rows}
    selection = freeze_selection(args.output / "selection.json", cases,
                                 {"development": list(cases), "validation": [], "final": []},
                                 {"source": args.source_fingerprint, "data": manifest["dataset_sha256"],
                                  "model": args.pool_pin, "config": fingerprint({**DESIGN, "arm": args.pool_arm}),
                                  "scorer": "category-1-complete-annotated-source-set-v1"},
                                 {"pool": 30, "top_k": 5, "nodes": 100, "edges": 300, "visits": 300, "seconds": 3600})
    limit = ResourceLimit()
    repeats: list[list[dict[str, Any]]] = [[], [], []]
    builds = {}
    for conversation in conversations:
        started = time.perf_counter()
        notes, repository = _notes(conversation)
        graph = GraphBuilder(GraphRepository()).rebuild_for_type(repository, MemoryType.EPISODIC)
        ranking = StructuralRanking(graph, notes)
        builds[conversation.id] = {"sha256": _graph_hash(graph), "nodes": len(graph.nodes), "edges": len(graph.edges),
                                   "elapsed_ms": (time.perf_counter() - started) * 1000}
        limit.check()
        matched = [row for row in parent_rows if row["conversation"] == conversation.id]
        for rows in repeats:
            for original in matched:
                rows.append(_compare(ranking, original, args.pool_arm))
                limit.check()
        atomic_write_json(args.output / "checkpoint.json", {"repeats": repeats, "builds": builds})
    freeze_json(args.output / "report.json", {"source": selection["fingerprint"], "pool": args.pool_pin,
        "design": DESIGN, "rows": repeats[0], "builds": builds, "summary": _summarize(repeats[0]),
        "warm_repeats": [{"rows": rows, "summary": _summarize(rows)} for rows in repeats[1:]], "peak_rss_bytes": limit.peak_rss,
        "generation_calls": 0, "wall_seconds": time.perf_counter() - limit.start})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "manifest", "cards", "output", "pool-report"):
        parser.add_argument("--" + argument, required=True, type=Path)
    for argument in ("commit", "source-fingerprint", "pool-pin"):
        parser.add_argument("--" + argument, required=True)
    parser.add_argument("--pool-arm", choices=["indexed", "lexical_reranked", "original", "lexical"], required=True)
    parser.add_argument("--pool-selection", type=Path)
    args = parser.parse_args()
    if args.pool_arm in {"original", "lexical"} and args.pool_selection is None:
        parser.error("An E5 pool requires its frozen selection")
    if args.output.exists():
        parser.error("Use a fresh output directory")
    run(args)


if __name__ == "__main__":
    main()
