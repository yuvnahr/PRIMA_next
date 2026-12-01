from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from config.frozen_json import fingerprint, freeze_json
from evaluation.experiments.phase4_lexical import SCOPE, exact_screen
from evaluation.experiments.phase4_retrieval import (
    CARD_SHA,
    DATASET_SHA,
    POOL,
    TOP,
    ResourceLimit,
    _index,
    _measure,
    _pack,
    _pair,
    _reopen_index,
    _rerank_parent,
)


def test_vector_archive_reopens_and_rejects_other_representation(tmp_path: Path) -> None:
    class Encoder:
        def encode(self, items, **_):
            return np.tile(np.array([[1, 0]], dtype=np.float32), (len(items), 1))

    store = tmp_path / "index"
    documents = {"turn1": "original evidence"}
    representation = {"pooling": "mean"}
    vectors = _index(store, Encoder(), documents, representation, 2, ResourceLimit())
    assert vectors.tolist() == [[1.0, 0.0]]

    import json

    pin = json.loads((store / "manifest.json").read_text(encoding="utf-8"))["fingerprint"]
    expected = {"ids": list(documents), "documents": fingerprint(documents), "representation": representation}
    with pytest.raises(ValueError, match="representation"):
        _reopen_index(store, {**expected, "representation": {"pooling": "lasttoken"}}, pin, 2)
    with (store / "vectors.npy").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="vector bytes"):
        _reopen_index(store, expected, pin, 2)


def test_matched_scores_and_context_denominators() -> None:
    class Tokenizer:
        def encode(self, text, **_):
            return text.split()

    assert _pack(["short", "long"], {"short": "one two\n", "long": "extra " * 1023}, Tokenizer()) == (["short"], 2)
    old = _measure(["wrong"], ["wrong"], {"right"}, 1, 0)
    new = _measure(["right", "wrong"], ["right"], {"right"}, 1, 0)
    result = _pair([{"id": "case", "conversation": "history", "arms": {"old": old, "new": new}}], "old", "new")
    assert result is not None
    assert result["delta"] == 1
    assert result["paired_case_ids"] == ["case"]
    assert result["conversation_units"] == 1
    assert result["bootstrap_95_ci"] is None


def test_model_free_lexical_arms_hold_the_pool_and_abstain_without_overlap() -> None:
    fixtures = exact_screen()
    assert set(fixtures) == {"exact_entity", "numeric_identifier", "exact_date", "negation", "rare_term", "no_overlap"}
    assert fixtures["no_overlap"]["ranks"]["sparse"] == fixtures["no_overlap"]["ranks"]["indexed"] == []
    for result in fixtures.values():
        index_rows = result["ranks"]["indexed"]
        reranked_rows = result["ranks"]["lexical_reranked"]
        assert len(set(index_rows)) == len(index_rows)
        assert set(index_rows) == set(reranked_rows)


def test_reranking_requires_the_same_budget_and_independently_pinned_pool(tmp_path: Path) -> None:
    representation = {"snapshot": "test"}
    manifest = {"selected_question_ids": ["conversation:1", "conversation:2"]}
    args = Namespace(parent=tmp_path / "report.json", parent_selection=tmp_path / "selection.json",
                     source_fingerprint="reranker-source")
    selection = freeze_json(args.parent_selection, {
        "identities": {"source": "retrieval-source", "data": DATASET_SHA, "model": fingerprint(representation),
                       "config": fingerprint({"reader": SCOPE, "cards": CARD_SHA})},
        "partitions": {"development": manifest["selected_question_ids"], "validation": [], "final": []},
        "caps": {"pool": POOL, "top": TOP, "evidence_tokens": 1024},
    })
    report = freeze_json(args.parent, {"source": "retrieval-source", "reader": SCOPE,
                                       "representation": representation, "selection": selection["fingerprint"]})
    args.parent_pin = report["fingerprint"]
    assert _rerank_parent(args, manifest, SCOPE) == report
    with pytest.raises(ValueError, match="same reader budget"):
        _rerank_parent(args, manifest, {**SCOPE, "evidence_tokens": 512})
    with pytest.raises(ValueError, match="frozen development protocol"):
        _rerank_parent(args, {"selected_question_ids": ["conversation:1"]}, SCOPE)
    args.parent_selection = None
    with pytest.raises(ValueError, match="pinned parent selection"):
        _rerank_parent(args, manifest, SCOPE)
