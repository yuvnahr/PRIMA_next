"""Archived GPT-OSS pooling implementation. The active route uses Qwen."""

from __future__ import annotations

import argparse
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer

from benchmarks.locomo.experiment import fingerprint
from config.frozen_json import fingerprint as identity_hash
from config.frozen_json import freeze_json, read_frozen_json
from evaluation.experiments.phase4_lexical import pack
from evaluation.experiments.phase4_reader import PROTOCOL_PIN
from evaluation.experiments.phase4_retrieval import (
    BATCH,
    CARD_SHA,
    DATASET_SHA,
    TOKENS,
    ResourceLimit,
    _run_dense_arms,
    _snapshot,
)
from evaluation.experiments.research_protocol import freeze_selection

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
ENCODING_FILE_SHA256 = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
SCOPE = {"reader": "gpt-oss:20b", "tokenizer_sha256": ENCODING_FILE_SHA256, "evidence_tokens": 1024}
WIDTH, PAD, EOS = 2880, 199999, 200002
FILES = {
    "config.json": (1806, "3a2a26ded679375b7928ddeca59764df7cea83220c1961035f6d6e232659e9ce"),
    "model.safetensors.index.json": (36355, "0e085b977c4c9942f85938828e8c989ed7d5cdabf852e4da6a67c116cd502cd1"),
    "model-00000-of-00002.safetensors": (4792272488, "16d0f997dcfc4462089d536bffe51b4bcea2f872f5c430be09ef8ed392312427"),
    "model-00001-of-00002.safetensors": (4798702184, "4fbe328ab445455d6f58dc73852b85873bd626986310abd91cd4d2ce3245eaea"),
    "model-00002-of-00002.safetensors": (4170342232, "a18106b209e9ab35c3406db4f6f12a927364a058b21e9d1373d682e20674b303"),
}
STAGED_BYTES = sum(size for size, _ in FILES.values())
DESIGN = {
    "control": "lasttoken", "candidate": "mean",
    "hypothesis": "Mean pooling can preserve cues distributed across a source turn.",
    "metric": "gold evidence recall@5 with paired conversation intervals",
    "minimum_recall_delta_pp": 3, "max_warm_p95_ratio": 2, "max_index_size_ratio": 4,
    "downstream_gate": "matched GPT-OSS reader and independent regression gates",
    "comparison": "same model and input bytes, with separate validated archives",
}


def representation(pooling: str, runtime: dict[str, str]) -> dict[str, Any]:
    if pooling not in {"mean", "lasttoken"}:
        raise ValueError("Expected mean or lasttoken pooling")
    return {"model": MODEL, "revision": REVISION, "artifacts": {name: sha for name, (_, sha) in FILES.items()},
            "tokenizer_sha256": ENCODING_FILE_SHA256, "layer": "final normalized backbone last_hidden_state",
            "pooling": pooling, "query_instruction": "", "query_processing": "verbatim",
            "document_processing": "verbatim raw turn", "special_tokens": "none except EOS for an empty encoding",
            "truncation": "right", "max_tokens": TOKENS, "padding": "dynamic right", "pad_id": PAD, "eos_id": EOS,
            "dimensions": WIDTH, "weight_format": "native MXFP4", "activation_dtype": "bfloat16",
            "pooling_and_vector_dtype": "float32", "normalization": "L2", "attention": "eager",
            "use_cache": False, "runtime": runtime}


def pool_hidden(hidden: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if hidden.ndim != 3 or hidden.shape[:2] != mask.shape or mask.dtype != torch.bool or not mask.any(dim=1).all():
        raise ValueError("Hidden states and nonempty token masks must align by batch and position")
    hidden = hidden.float()
    if pooling == "mean":
        values = torch.where(mask.unsqueeze(-1), hidden, 0).sum(dim=1) / mask.sum(dim=1, keepdim=True)
    elif pooling == "lasttoken":
        positions = torch.arange(mask.shape[1], device=mask.device).masked_fill(~mask, -1).max(dim=1).values
        values = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions]
    else:
        raise ValueError("Expected mean or lasttoken pooling")
    norms = torch.linalg.vector_norm(values, dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("GPT-OSS pooling yielded a zero or non-finite vector")
    return values / norms


class HiddenStateEncoder:
    """Supply the existing indexer with pooled vectors from the GPT-OSS backbone."""

    def __init__(self, backbone: Any, tokenizer: Tokenizer, pooling: str, width: int = WIDTH) -> None:
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(TOKENS, direction="right")
        self.pooling = pooling
        self.width = width

    def encode(self, items: list[str], **_: Any) -> np.ndarray:
        if not items or len(items) > BATCH:
            raise ValueError("Encoding batch exceeds the frozen bounds")
        tokens = [item.ids or [EOS] for item in self.tokenizer.encode_batch(items, add_special_tokens=False)]
        width = max(map(len, tokens))
        input_ids = torch.tensor([item + [PAD] * (width - len(item)) for item in tokens])
        mask = torch.arange(width) < torch.tensor([len(item) for item in tokens]).unsqueeze(-1)
        with torch.inference_mode():
            hidden = self.backbone(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
            if hidden.ndim != 3 or hidden.shape[-1] != self.width:
                raise ValueError("GPT-OSS hidden dimension differs from the pinned representation")
            return pool_hidden(hidden, mask, self.pooling).cpu().numpy()


def _stage_guard(model_dir: Path | None, disk_gib: int, rss_gib: int) -> Path:
    if STAGED_BYTES + 256 * 2**20 > disk_gib * 2**30:
        raise ValueError("The pinned GPT-OSS checkpoint and index reserve exceed the disk cap")
    if STAGED_BYTES + 2 * 2**30 > min(rss_gib * 2**30, psutil.virtual_memory().available):
        raise ValueError("The pinned checkpoint and loading reserve exceed the RSS cap or available RAM")
    if model_dir is None or not model_dir.is_dir():
        raise ValueError("Supply an explicit local GPT-OSS checkpoint directory")
    if {item.name for item in model_dir.iterdir()} != FILES.keys():
        raise ValueError("Stage exactly the pinned checkpoint files in a dedicated directory")
    for name, (size, sha) in FILES.items():
        path = model_dir / name
        if not path.is_file() or path.stat().st_size != size or fingerprint(path) != sha:
            raise ValueError(f"Staged GPT-OSS file differs from the pinned release: {name}")
    return model_dir


def _load(path: Path, threads: int) -> tuple[Any, dict[str, str]]:
    from transformers import GptOssForCausalLM, Mxfp4Config
    from transformers.quantizers.quantizer_mxfp4 import Mxfp4HfQuantizer

    if torch.cuda.is_available() or torch.xpu.is_available():
        raise ValueError("This plan requires a CPU-only runtime")
    quantizer = Mxfp4HfQuantizer(Mxfp4Config(dequantize=False), pre_quantized=True)
    quantizer.validate_environment()
    if quantizer.quantization_config.dequantize:
        raise ValueError("Native CPU MXFP4 kernels are required. BF16 weight fallback exceeds this plan.")
    torch.set_num_threads(threads)
    runtime = {name: version(name) for name in ("torch", "transformers", "tokenizers", "kernels", "triton")}
    model = GptOssForCausalLM.from_pretrained(
        str(path), revision=REVISION, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cpu"}, use_kernels=True, attn_implementation="eager",
    )
    if (not model.is_quantized or model.hf_quantizer.quantization_config.dequantize
            or model.config.hidden_size != WIDTH or model.dtype != torch.bfloat16):
        raise RuntimeError("Loaded model does not match the frozen native MXFP4 representation")
    return model.eval().model, runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "manifest", "cards", "protocol", "tokenizer", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("commit", "source-fingerprint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--pooling", choices=("mean", "lasttoken"), required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--disk-gib", type=int)
    parser.add_argument("--rss-gib", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    manifest, conversations = _snapshot(args)
    protocol = read_frozen_json(args.protocol, PROTOCOL_PIN)
    caps = {**protocol["retrieval"], "compute_threads": protocol["shared_caps"]["compute_threads"],
            "cold_repeats": 1, "warm_repeats": 2, "spend_usd": 0, "remote_calls": 0}
    for key in ("disk_gib", "rss_gib"):
        amount = getattr(args, key)
        if amount is not None:
            if amount < 1:
                parser.error("Resource limits must be positive")
            caps[key] = amount
    if fingerprint(args.tokenizer) != ENCODING_FILE_SHA256:
        raise ValueError("Tokenizer differs from the pinned GPT-OSS release")
    cases = {key: key.split(":", 1)[0] for key in manifest["selected_question_ids"]}
    planned = representation(args.pooling, {})
    freeze_json(args.output / "plan.json", {"source": args.source_fingerprint, "commit": args.commit,
        "protocol": PROTOCOL_PIN, "data": DATASET_SHA, "reader": SCOPE, "ids": list(cases), "representation": planned,
        "design": DESIGN, "caps": caps, "published_model_bytes": STAGED_BYTES, "generated_answers": 0})
    if not args.execute:
        return
    limit = ResourceLimit(rss_gib=caps["rss_gib"])
    path = _stage_guard(args.model_dir, caps["disk_gib"], caps["rss_gib"])
    started = time.perf_counter()
    backbone, runtime = _load(path, caps["compute_threads"])
    load_ms = (time.perf_counter() - started) * 1000
    limit.check()
    effective = representation(args.pooling, runtime)
    selection = freeze_selection(args.output / "selection.json", cases,
                        {"development": list(cases), "validation": [], "final": []},
                        {"source": args.source_fingerprint, "data": DATASET_SHA, "model": identity_hash(effective),
                         "config": identity_hash({"cards": CARD_SHA, "reader": SCOPE, "protocol": PROTOCOL_PIN, "design": DESIGN}),
                         "scorer": "source-turn-membership-v1"}, caps)
    model_tokenizer = Tokenizer.from_file(str(args.tokenizer))
    reader_tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = HiddenStateEncoder(backbone, model_tokenizer, args.pooling)
    _run_dense_arms(args, manifest, conversations, model, WIDTH, "", effective, selection, limit, load_ms,
                    SCOPE, lambda ids, snippets: pack(ids, snippets, reader_tokenizer))


if __name__ == "__main__":
    raise SystemExit("Historical Phase 4 arm. Use the active Qwen experiment.")
