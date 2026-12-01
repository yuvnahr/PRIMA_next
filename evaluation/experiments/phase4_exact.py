"""Small offline exact-detail retrieval screen, independent of LoCoMo."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from benchmarks.common.interfaces import Conversation, ConversationTurn
from benchmarks.common.source_identity import require_reviewed_source, source_identity
from config.frozen_json import fingerprint, freeze_json
from evaluation.experiments.phase4_retrieval import ENCODERS, ResourceLimit, _encoding, _model_files, _notes, _rankings
from evaluation.experiments.research_protocol import freeze_selection
from memory.retrieval.lexical_index import LexicalIndex

CASES = {
    "exact_entity": ("Nerea Sévrine storage bin?", "Nerea Sévrine uses bin Azure.",
                     [f"Nerea Severine uses storage bin {value}." for value in range(5)]),
    "numeric_identifier": ("Which bay holds AX-17?", "AX-17 is in bay Eight.",
                           [f"AX-170{value} is in bay {value}." for value in range(5)]),
    "exact_date": ("What occurs on 2026-11-18?", "2026-11-18: annex inspection.",
                   [f"2026-11-1{value}: classroom inspection." for value in range(1, 6)]),
    "negation": ("Which ZX-3 was not booked?", "I did not book ZX-3.",
                 [f"I did book ZX-3 for attendee {value}." for value in range(5)]),
    "rare_term": ("Who brought the chrysoprase compass?", "Mira brought a chrysoprase compass.",
                  [f"Team {value} brought a turquoise compass." for value in range(5)]),
    "no_overlap": ("zyzygyquasar", "", [f"An office stores batch {value}." for value in range(6)]),
}


def learned_exact_screen(model: Any, width: int, instruction: str, limit: ResourceLimit) -> dict[str, Any]:
    rows = {}
    for key, (query, support, distractors) in CASES.items():
        source = [*distractors, support] if support else distractors
        notes, repository = _notes(Conversation(key, [
            ConversationTurn("Mira", line, str(position), "s1") for position, line in enumerate(source)
        ]))
        corpus = {item: note.content for item, note in notes.items()}
        matrix = _encoding(model, source, "", width, limit)
        vector = _encoding(model, [query], instruction, width, limit)[0]
        ranks, timings, _ = _rankings(query, notes, repository, LexicalIndex(corpus), matrix, vector, key, 0)
        gold = f"{key}:{len(source) - 1}" if support else None
        if not gold and (ranks["sparse"] or ranks["indexed"]):
            raise ValueError("Exact fixture with no overlap admitted lexical evidence")
        rows[key] = {"gold": gold, "ranks": ranks, "timings_ms": timings,
                     "top_five": {arm: gold in ids[:5] if gold else None for arm, ids in ranks.items()}}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-fingerprint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or os.getenv("HF_HUB_OFFLINE") != "1" or os.getenv("TRANSFORMERS_OFFLINE") != "1":
        parser.error("Use a fresh output and require both offline environment flags")
    import torch
    from sentence_transformers import SentenceTransformer

    require_reviewed_source(source_identity(Path(__file__).resolve().parents[2]), args.commit, args.source_fingerprint)
    identifier, revision, width, _, _ = ENCODERS["minilm"]
    path, artifact = _model_files(identifier, revision)
    selection = freeze_selection(args.output / "selection.json", {key: key for key in CASES},
        {"development": list(CASES), "validation": [], "final": []},
        {"source": args.source_fingerprint, "data": fingerprint(CASES), "model": artifact["artifact_sha256"],
         "config": "minilm-raw-256-top-five-no-reader", "scorer": "authored-exact-source-turn-v1"},
        {"pool": 30, "top": 5, "encode_tokens": 256, "threads": 2, "generation_calls": 0})
    torch.set_num_threads(2)
    model = SentenceTransformer(path, device="cpu", local_files_only=True, trust_remote_code=False)
    model.max_seq_length = 256
    limit = ResourceLimit()
    rows = learned_exact_screen(model, width, "", limit)
    freeze_json(args.output / "report.json", {"selection": selection["fingerprint"], "model": artifact,
        "rows": rows, "peak_rss_bytes": limit.peak_rss, "encoding_operations": limit.encodings, "generation_calls": 0})


if __name__ == "__main__":
    main()
