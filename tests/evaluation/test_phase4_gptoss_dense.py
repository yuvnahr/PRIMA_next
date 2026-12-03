from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from benchmarks.common.interfaces import Conversation, ConversationQuestion, ConversationTurn
from config.frozen_json import fingerprint, read_frozen_json
from evaluation.experiments import phase4_gptoss_dense as dense
from evaluation.experiments.phase4_retrieval import ResourceLimit, _index, _reopen_index, _run_dense_arms


def test_pooling_respects_masks_and_rejects_empty_or_invalid_vectors() -> None:
    hidden = torch.tensor([[[float("nan"), 0], [0, 2], [4, 0]], [[3, 0], [0, 0], [0, 5]]])
    mask = torch.tensor([[False, True, True], [True, False, True]])
    mean = dense.pool_hidden(hidden, mask, "mean")
    last = dense.pool_hidden(hidden, mask, "lasttoken")
    torch.testing.assert_close(mean, torch.tensor([[2, 1], [1.5, 2.5]]) / torch.tensor([[5.0], [8.5]]).sqrt())
    torch.testing.assert_close(last, torch.tensor([[1.0, 0], [0, 1.0]]))
    with pytest.raises(ValueError, match="nonempty"):
        dense.pool_hidden(hidden, torch.zeros_like(mask), "mean")
    with pytest.raises(ValueError, match="non-finite"):
        dense.pool_hidden(hidden, torch.ones_like(mask), "mean")
    with pytest.raises(ValueError, match="zero"):
        dense.pool_hidden(torch.zeros_like(hidden), mask, "lasttoken")


def test_encoder_builds_distinct_checksummed_indexes_with_frozen_truncation(tmp_path: Path) -> None:
    tokenizer = Tokenizer(models.WordLevel({"A": 0, "B": 1}))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    calls = []

    def backbone(input_ids, attention_mask, use_cache):
        assert not use_cache and torch.is_inference_mode_enabled()
        calls.append((input_ids, attention_mask))
        lookup = torch.stack(((input_ids == 0).float() * 2, (input_ids == 1).float()))
        return SimpleNamespace(last_hidden_state=lookup.permute(1, 2, 0))

    docs = {"turn-a": "A " * 255 + "B A", "turn-b": "B"}
    pooled = {}
    for kind in ("mean", "lasttoken"):
        encoder = dense.HiddenStateEncoder(backbone, tokenizer, kind, width=2)
        identity = {**dense.representation(kind, {}), "dimensions": 2}
        path = tmp_path / kind
        pooled[kind] = _index(path, encoder, docs, identity, 2, ResourceLimit())
    ids, mask = calls[0]
    assert ids.shape == (2, 256)
    assert ids[0, -1] == 1 and ids[1, -1] == dense.PAD
    assert mask.sum(dim=1).tolist() == [256, 1]
    np.testing.assert_allclose(pooled["lasttoken"], [[0, 1], [0, 1]])
    assert pooled["mean"][0, 0] > .99
    path = tmp_path / "mean"
    pin = read_frozen_json(path / "manifest.json")["fingerprint"]
    with pytest.raises(ValueError, match="representation"):
        _reopen_index(path, {"ids": list(docs), "documents": fingerprint(docs),
                       "representation": {**dense.representation("lasttoken", {}), "dimensions": 2}}, pin, 2)


def test_stage_guard_refuses_caps_and_shadow_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="disk cap"):
        dense._stage_guard(None, disk_gib=4, rss_gib=6)
    with pytest.raises(ValueError, match="RSS cap"):
        dense._stage_guard(None, disk_gib=16, rss_gib=6)
    monkeypatch.setattr(dense, "STAGED_BYTES", 1)
    monkeypatch.setattr(dense.psutil, "virtual_memory", lambda: SimpleNamespace(available=10 * 2**30))
    config = tmp_path / "config.json"
    config.write_bytes(b"{}")
    monkeypatch.setattr(dense, "FILES", {config.name: (2, dense.fingerprint(config))})
    assert dense._stage_guard(tmp_path, disk_gib=4, rss_gib=6) == tmp_path
    config.write_bytes(b"[]")
    with pytest.raises(ValueError, match="differs"):
        dense._stage_guard(tmp_path, disk_gib=4, rss_gib=6)
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="exactly"):
        dense._stage_guard(tmp_path, disk_gib=4, rss_gib=6)


def test_dense_campaign_publishes_dense_hybrid_and_matched_controls(tmp_path: Path) -> None:
    class Encoder:
        def encode(self, items, **_):
            return np.tile(np.array([[1, 0]], dtype=np.float32), (len(items), 1))

    convo = Conversation("toy", [ConversationTurn("Alex", "tea", "D1:1")],
                         [ConversationQuestion("tea", question_id="q", category="4", evidence=("D1:1",))])
    out = tmp_path / "arm"
    out.mkdir()
    _run_dense_arms(
        Namespace(output=out, source_fingerprint="test"), {"selected_question_ids": ["toy:q"]}, [convo],
        Encoder(), 2, "", {"pooling": "mean"}, {"fingerprint": "test"}, ResourceLimit(), 0, dense.SCOPE,
        lambda ids, snippets: (ids, len(ids)),
    )
    report = read_frozen_json(out / "report.json")
    assert len(report["rows"]) == 3 and report["generation_calls"] == 0
    for trial in report["rows"]:
        assert [row["id"] for row in trial] == ["toy:q"]
        arms = trial[0]["arms"]
        assert arms["dense"]["candidate_ids"] == arms["indexed_hybrid"]["candidate_ids"] == ["toy:D1:1"]
        assert arms["no_memory"]["supplied_ids"] == []
