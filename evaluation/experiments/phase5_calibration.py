"""Run the Phase 5 development-only TF-IDF calibration diagnostic."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from affect.taxonomies.goemotions import LABELS
from benchmarks.common.source_identity import require_reviewed_source, source_identity
from benchmarks.goemotions.dataset import load_labels
from benchmarks.goemotions.metrics import evaluate, probability_metrics
from benchmarks.goemotions.training.calibration import fit_temperature
from benchmarks.goemotions.training.classical import _dependencies, _fit_model
from benchmarks.goemotions.training.data import load_split, multi_hot
from benchmarks.goemotions.training.thresholds import select_thresholds
from config.frozen_json import fingerprint, freeze_json
from evaluation.experiments.phase4_retrieval import ResourceLimit
from evaluation.experiments.research_protocol import freeze_selection

CRLF_PINS = {
    "dev.tsv": "8f629aa53c1b1d6dd023b168e3762a09f4d1f4e575fcd9035c02bd74170ef56b",
    "train.tsv": "a8336fed4b2f651b11c6a6c65e4dab122fa9da28f49b200a892c71094eeba109",
    "emotions.txt": "932218ae8b67b25341eec30f785580207e952fa8eb2c917807ad5eb439a8f901",
}
RATER_PINS = {
    "goemotions_1.csv": "cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3",
    "goemotions_2.csv": "f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d",
    "goemotions_3.csv": "467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af",
}
SEED = 20261127


def rater_data(data_dir, ids):
    votes, metadata, raw_pins = defaultdict(dict), {}, {}
    for name, pin in RATER_PINS.items():
        path = data_dir / name
        raw_pins[path.name] = sha256(path.read_bytes()).hexdigest()
        if raw_pins[path.name] != pin:
            raise ValueError(f"Frozen GoEmotions rater archive mismatch: {name}")
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = row["id"]
                if key not in ids:
                    continue
                current = (row["author"], row["link_id"], float(row["created_utc"]))
                if metadata.setdefault(key, current) != current:
                    raise ValueError(f"Contradictory rater metadata for {key}")
                if row["example_very_unclear"].lower() == "false":
                    vote = tuple(int(row[label]) for label in LABELS)
                    if votes[key].setdefault(row["rater_id"], vote) != vote:
                        raise ValueError(f"Contradictory votes for {key}")
    return votes, metadata, raw_pins


def group_rows(rows, metadata):
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    owners = {}
    for index, row in enumerate(rows):
        author, thread, _ = metadata.get(row.example_id, ("", "", 0))
        for identity in (("text", row.text), ("author", author), ("thread", thread)):
            if identity[1] and identity[1] not in {"[deleted]", "[removed]"}:
                parents[root(index)] = root(owners.setdefault(identity, index))
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    units = list(groups.values())
    random.Random(SEED).shuffle(units)  # noqa: S311 # nosec B311
    if sorted(index for group in units for index in group) != list(range(len(rows))):
        raise RuntimeError("Grouped split lost or duplicated comments")
    return units


def probability_rows(values):
    return [dict(zip(LABELS, row, strict=True)) for row in values.tolist()]


def log_loss(probabilities, targets):
    safe = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return float(np.mean(-targets * np.log(safe) - (1 - targets) * np.log1p(-safe)))


def score(probabilities, truths, targets, thresholds):
    selected = probabilities >= thresholds
    predictions = [frozenset(label for label, flag in zip(LABELS, row, strict=True) if flag) for row in selected]
    confidence = np.min(np.abs(probabilities - thresholds), axis=1)
    rank = np.argsort(-confidence, kind="stable")
    omissions = np.sum(targets * ~selected, axis=1) / np.maximum(1, targets.sum(axis=1))
    reliability = []
    for bucket in range(10):
        mask = np.minimum(9, (probabilities * 10).astype(int)) == bucket
        reliability.append({"bin": bucket, "n": int(mask.sum()),
                            "mean_score": float(probabilities[mask].mean()) if mask.any() else None,
                            "positive_rate": float(targets[mask].mean()) if mask.any() else None})
    risk_coverage = []
    for fraction in (0.25, 0.5, 0.75, 1.0):
        kept = rank[:max(1, int(fraction * len(rank)))]
        risk_coverage.append({"coverage": len(kept) / len(rank), "omission_loss": float(omissions[kept].mean()),
                              "mean_set_size": float(selected[kept].sum(axis=1).mean())})
    return {**evaluate(truths, predictions, list(LABELS)), **probability_metrics(truths, probability_rows(probabilities), list(LABELS)),
            "binary_log_loss": log_loss(probabilities, targets), "reliability": reliability, "risk_coverage": risk_coverage}


def run(data_dir: Path, output: Path, *, commit: str, source_fingerprint: str) -> None:
    started = perf_counter()
    limit = ResourceLimit(rss_gib=6)
    source = source_identity(Path(__file__).resolve().parents[2])
    require_reviewed_source(source, commit, source_fingerprint)
    if output.exists():
        raise ValueError("Use a new output directory")
    input_pins = {}
    for name, pin in CRLF_PINS.items():
        data = (data_dir / name).read_bytes()
        canonical = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if sha256(canonical).hexdigest() != pin:
            raise ValueError(f"Frozen GoEmotions input mismatch: {name}")
        input_pins[name] = sha256(data).hexdigest()
    if tuple(load_labels(data_dir / "emotions.txt")) != LABELS:
        raise ValueError("Unexpected ordered taxonomy")
    train, dev = load_split(data_dir, "train"), load_split(data_dir, "dev")
    train_ids, train_text = {row.example_id for row in train}, {row.text for row in train}
    if (len(dev) != 5426 or len(train_ids) != 43410 or len({row.example_id for row in dev}) != len(dev)
            or any(row.example_id in train_ids for row in dev)):
        raise ValueError("Unexpected official split sizes or IDs")
    rows = [row for row in dev if row.text not in train_text]
    votes, metadata, raw_pins = rater_data(data_dir, {row.example_id for row in rows})
    limit.check()
    units = group_rows(rows, metadata)
    n = len(units)
    unit_splits = {"temperature": units[:3*n//5], "threshold": units[3*n//5:4*n//5], "diagnostic": units[4*n//5:]}
    splits = {name: np.array(sorted(index for group in groups for index in group)) for name, groups in unit_splits.items()}
    development_roles = freeze_json(output / "development_roles.json", {
        "schema_version": 1, "commit": commit, "source_fingerprint": source["source_fingerprint"],
        "train_dev_and_labels_sha256": input_pins, "frozen_crlf_sha256": CRLF_PINS, "raw_annotations": raw_pins,
        "labels_sha256": fingerprint(list(LABELS)), "official_dev_ids_sha256": fingerprint([row.example_id for row in dev]),
        "removed_training_text_overlaps": len(dev) - len(rows), "seed": SEED,
        "units": {name: [[rows[index].example_id for index in group] for group in groups] for name, groups in unit_splits.items()},
        "model": {"id": "tfidf-word-logreg", "preprocessing": "word 1-2 grams; unbalanced; defaults in pinned estimator",
                  "seed": 13, "dependencies": _dependencies()},
        "guards": {"max_comments": 5500, "max_seconds": 3600, "max_rss_gib": 6, "compute_threads": 2,
                   "model_calls": 0, "brier_reduction": 0.01, "max_micro_macro_f1_drop": 0.01,
                   "min_threshold_support": 5, "vote_brier_reduction": 0.01},
    })
    ids = [row.example_id for row in rows]
    selection = freeze_selection(output / "selection.json", {ids[i]: ids[group[0]] for group in units for i in group},
        {"development": ids, "validation": [], "final": []}, {
            "source": source["source_fingerprint"], "data": fingerprint({**input_pins, **raw_pins}),
            "model": fingerprint(development_roles["model"]), "config": development_roles["fingerprint"],
            "scorer": fingerprint([source["files"][name] for name in (
                "evaluation/experiments/phase5_calibration.py", "benchmarks/goemotions/metrics.py")]),
        }, development_roles["guards"])
    limit.check()
    with threadpool_limits(limits=2):
        payload = _fit_model(data_dir, "word", False, 13)
        vectorizer, classifier = payload["vectorizer"], payload["classifier"]
        logits = classifier.decision_function(vectorizer.transform([row.text for row in rows]))
    limit.check()
    if logits.shape != (len(rows), len(LABELS)) or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits for every selected comment and ordered label")
    targets = np.array([multi_hot(row, list(LABELS)) for row in rows])
    calibration, tune, scored = (splits[name] for name in ("temperature", "threshold", "diagnostic"))
    chosen = fit_temperature(logits[calibration].tolist(), targets[calibration].tolist())
    raw = expit(logits)
    calibrated = expit(logits / chosen["temperature"])
    tuning_truths = [rows[i].labels for i in tune]
    tuned = select_thresholds(probability_rows(calibrated[tune]), tuning_truths, LABELS)
    thresholds = np.array([tuned["thresholds"][label] for label in LABELS])
    soft = {
        i: np.mean(list(votes[rows[i].example_id].values()), axis=0) for i in range(len(rows))
        if len(votes.get(rows[i].example_id, ())) >= 2
    }
    vote_fit = [i for i in calibration if i in soft]
    vote_score = [i for i in scored if i in soft]
    vote_temp = fit_temperature(logits[vote_fit].tolist(), [soft[i].tolist() for i in vote_fit])["temperature"]
    limit.check()
    weights = [vectorizer.idf_, *(array for est in classifier.estimators_ for array in (est.coef_, est.intercept_))]
    fitted = freeze_json(output / "candidate.json", {"selection": selection["fingerprint"], "temperature": chosen,
        "thresholds": tuned, "vote_temperature": vote_temp,
        "vocabulary_sha256": fingerprint({term: int(index) for term, index in vectorizer.vocabulary_.items()}),
        "weights_sha256": sha256(b"".join(array.tobytes() for array in weights)).hexdigest(),
        "logits_sha256": sha256(logits.tobytes()).hexdigest()})
    arms = {"raw_preserve_labels": (raw, np.full(len(LABELS), 0.5)),
            "temperature_only": (calibrated, np.full(len(LABELS), 0.5)), "temperature_thresholds": (calibrated, thresholds)}
    if not np.array_equal(raw >= 0.5, calibrated >= 0.5):
        raise RuntimeError("Scalar temperature changed the preserve-label decision")
    chronology = sorted((i for i in scored if rows[i].example_id in metadata),
                        key=lambda i: metadata[rows[i].example_id][2])
    quartile = len(chronology) // 4
    strata = {"all": scored, "earliest_quartile": chronology[:quartile], "latest_quartile": chronology[-quartile:]}
    metrics = {stratum: {name: score(p[ids], [rows[i].labels for i in ids], targets[ids], boundaries)
                         for name, (p, boundaries) in arms.items()} for stratum, ids in strata.items()}
    vote_target = np.array([soft[i] for i in vote_score])
    vote_probs = {"raw": raw[vote_score], "hard_temperature": calibrated[vote_score],
                  "vote_temperature": expit(logits[vote_score] / vote_temp)}
    vote_metrics = {"count": len(vote_score), "fit_count": len(vote_fit), "disagreement": int(np.count_nonzero(
        np.any((vote_target > 0) & (vote_target < 1), axis=1))), "against_fractional_votes": {
            name: {"brier": float(np.mean((p - vote_target) ** 2)), "binary_log_loss": log_loss(p, vote_target)}
            for name, p in vote_probs.items()}}
    limit.check()
    freeze_json(output / "report.json", {"candidate": fitted["fingerprint"], "metrics": metrics, "votes": vote_metrics,
        "comment_counts": {name: len(ids) for name, ids in strata.items()}, "model_calls": 0,
        "observed_rater_metadata": len(metadata), "seconds": perf_counter() - started, "peak_rss_bytes": limit.peak_rss,
        "official_test_opened": False, "production_calibration_artifact": False})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-fingerprint", required=True)
    args = parser.parse_args()
    run(args.data, args.output, commit=args.commit, source_fingerprint=args.source_fingerprint)


if __name__ == "__main__":
    main()
