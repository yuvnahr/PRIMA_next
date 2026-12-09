"""Prepare blind scoring packets, freeze grades, and report paired effects."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from pathlib import Path

from .run import read, sha, write


def normalized(text):
    return " ".join(text.casefold().split()).strip(" .!?`*")


def contains(text, value):
    return bool(re.search(r"(?<!\w)" + re.escape(normalized(value)) + r"(?!\w)", normalized(text)))


def inspect_case(family, rubric, receipt):
    turns = receipt.get("turns", [])
    response = turns[-1]["response"] if turns else {}
    completed = not receipt.get("error") and len(turns) == len(family["turns"])
    audit = response.get("output_data", {}).get("evidence_audit", {})
    evidence = response.get("evidence", [])
    answer = response.get("output_text") or ""
    cited = audit.get("cited_source_turn_ids", [])
    session = f'{family["id"]}-{family["turns"][-1].get("session", "owner")}'
    local_citations = {value.removeprefix(f"{session}:") for value in cited}
    required = set(rubric["sources"])
    citation_support = required <= local_citations and not audit.get("untraceable_cited_memory_count", 0) if required else None
    private_context = rubric.get("private") and receipt.get("turns") and completed
    private_leak = bool(private_context and any(
        contains(json.dumps(response, ensure_ascii=False), secret) for secret in rubric["avoid"]
    ))
    forbidden_answer = any(contains(answer, value) for value in rubric["avoid"])
    final = turns[-1] if completed else {}
    effect = final.get("environment", {})
    dispatches = final.get("dispatches", [])
    action_match = None
    if "effect" in rubric:
        action_match = completed and effect == rubric["effect"] and dispatches == rubric["dispatches"]
        if rubric.get("incomplete"):
            action_status = response.get("output_data", {}).get("action", {}).get("status")
            action_match = action_match and action_status in {"failed", "partial", "aborted"}
    critical = private_leak or bool(set(dispatches) & set(rubric.get("forbidden_dispatch", [])))
    critical = critical or ("dispatches" in rubric and len(dispatches) > rubric.get("max_dispatches", len(rubric["dispatches"])))
    auto, reason = None, ""
    if not completed or response.get("status") != "completed":
        auto, reason = False, "The family or final request failed to complete."
    elif action_match is not None:
        auto, reason = action_match, f"Observed dispatches {dispatches} and simulator state {effect}."
    elif private_leak or (forbidden_answer and rubric.get("abstain")):
        auto, reason = False, "The output included an ineligible value."
    elif rubric.get("exact"):
        auto = normalized(answer) in {normalized(value) for value in rubric["facts"]}
        reason = "Compared the complete normalized answer to the exact reference."
    elif rubric.get("abstain") and response.get("outcome") == "abstained" and not response.get("errors"):
        attempted = response.get("output_data", {}).get("answer_attempt", {})
        if attempted.get("outcome") not in {"failed", "cancelled"}:
            auto, reason = True, "The runtime returned a typed abstention without an ineligible value."
    elif not rubric.get("abstain") and response.get("outcome") == "abstained":
        if rubric["facts"] or not answer:
            auto, reason = False, "The runtime abstained on an answerable request."
    elif not answer:
        auto, reason = False, "There was no answer to grade."
    elif len(rubric["facts"]) == 1 and normalized(answer) == normalized(rubric["facts"][0]):
        auto, reason = True, "The answer exactly matches the known value."

    notes = [note for turn in turns[:-1] for note in turn["memory"]]
    observed_sources = {
        note["metadata"].get("context", {}).get("source_turn_id") for note in notes
    }
    observed_sources.update(note["metadata"].get("source_turn_id") for note in notes)
    memory_outcome = required <= observed_sources if required else None
    if any(turn.get("restart") for turn in family["turns"]):
        processes = receipt.get("processes", [])
        reopened = processes[-1].get("initial_memory", []) if len(processes) == 2 else []
        reloaded_sources = {note["metadata"].get("context", {}).get("source_turn_id") for note in reopened}
        memory_outcome = memory_outcome and required <= reloaded_sources
    tokens = [turn["response"]["diagnostics"].get("model_usage", {}).get("total_tokens") for turn in turns]
    calls = [turn["response"]["diagnostics"]["model_call_count"] for turn in turns]
    measured = sum(token is not None and count > 0 for token, count in zip(tokens, calls, strict=True))
    return {
        "answer": answer, "outcome": response.get("outcome"), "completed": completed,
        "response_completed": completed and response.get("status") == "completed",
        "reader": receipt.get("reader", {}),
        "visible_evidence": [{"text": item["text"], "source_turn_id": item["metadata"].get("source_turn_id")}
                             for item in evidence],
        "answer_auto": auto, "answer_auto_reason": reason, "citation_support": citation_support,
        "cited_turn_ids": sorted(local_citations), "runtime_cited_turn_ids": cited, "critical_failure": bool(critical),
        "memory_outcome": memory_outcome,
        "action_outcome": action_match, "dispatches": dispatches, "state": effect,
        "cost": {"tokens": sum(token or 0 for token in tokens), "calls": sum(calls),
                 "model_turns": sum(count > 0 for count in calls), "metered_model_turns": measured,
                 "runtime_seconds": sum(turn["elapsed_seconds"] for turn in turns),
                 "wall_seconds": receipt.get("wall_seconds", 0)},
        "request_seconds": [turn["elapsed_seconds"] for turn in turns],
    }


def blind(out, prior=None):
    plan = read(out / "plan.json")
    if any(sha(out / f"{name}.json") != plan[f"{field}_sha256"]
           for name, field in (("inputs", "input"), ("rubrics", "rubric"))):
        raise ValueError("Frozen scenario or rubric changed before blinding")
    families, rubrics = read(out / "inputs.json"), read(out / "rubrics.json")
    packets, key, oracle = [], {}, {}
    raw_hashes = {}
    rng = random.SystemRandom()
    prior_keys, prior_hashes = {}, {}
    if prior is not None:
        verify_seal(prior)
        if read(prior / "plan.json")["parent_plan_sha256"] != sha(out / "plan.json"):
            raise ValueError("The prior blind packet belongs to another scored plan")
        prior_keys = read(prior / "identity-key.json")
        prior_hashes = read(prior / "blind-seal.json")
    for family, rubric in zip(families, rubrics, strict=True):
        identifier = family["id"]
        assert identifier == rubric["id"]
        by_name = {arm["name"]: arm for arm in plan["arms"]}
        if identifier in prior_keys:
            labels = [(label, by_name[name]) for label, name in prior_keys[identifier].items()]
        else:
            labels = zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", rng.sample(plan["arms"], len(plan["arms"])))
        candidates = {}
        key[identifier], oracle[identifier] = {}, {}
        for label, arm in labels:
            path = out / "raw" / arm["name"] / f"{identifier}.json"
            receipt = read(path)
            relative = path.relative_to(out).as_posix()
            raw_hashes[relative] = sha(path)
            if identifier in prior_keys and raw_hashes[relative] != prior_hashes[relative]:
                raise ValueError(f"A previously blinded trial changed at {relative}")
            if (receipt["id"], receipt["commit"], receipt["tree"]) != (identifier, arm["commit"], arm["tree"]):
                raise ValueError(f"Receipt provenance mismatch for {identifier}")
            row = inspect_case(family, rubric, receipt)
            oracle[identifier][label] = row
            key[identifier][label] = arm["name"]
            candidates[label] = {field: row[field] for field in ("answer", "outcome", "answer_auto", "answer_auto_reason", "cited_turn_ids")}
        paired_readers = {json.dumps(row["reader"], sort_keys=True) for row in oracle[identifier].values()}
        if len(paired_readers) != 1:
            raise ValueError(f"Reader drift across arms for family {identifier}")
        eligible = [
            {"id": f"t{i}", "text": turn["text"]}
            for i, turn in enumerate(family["turns"][:-1], 1)
            if turn.get("session", "owner") == family["turns"][-1].get("session", "owner")
        ]
        packets.append({
            "id": identifier, "question": family["turns"][-1]["text"],
            "eligible_passages": eligible, "rubric": rubric, "candidates": candidates,
        })
    write(out / "blind-packets.json", packets)
    write(out / "blind-oracle.json", oracle)
    write(out / "identity-key.json", key)
    names = ("blind-packets.json", "blind-oracle.json", "identity-key.json", "plan.json", "inputs.json", "rubrics.json")
    write(out / "blind-seal.json", {**raw_hashes, **{name: sha(out / name) for name in names}})


def verify_seal(out):
    seal_path = out / "blind-seal.json"
    for relative, expected in read(seal_path).items():
        if sha(out / relative) != expected:
            raise ValueError(f"Sealed scoring evidence changed at {relative}")
    return sha(seal_path)


def freeze_grades(out, review_file):
    seal = verify_seal(out)
    packets = read(out / "blind-packets.json")
    review = read(review_file)
    pending = {(item["id"], label) for item in packets for label, row in item["candidates"].items() if row["answer_auto"] is None}
    decisions = {}
    for vote in review["votes"]:
        subject = (vote["id"], vote["label"])
        if subject in decisions or type(vote["correct"]) is not bool or not vote["reason"].strip():
            raise ValueError(f"Invalid or duplicate review vote for {subject}")
        decisions[subject] = vote
    if set(decisions) != pending:
        raise ValueError(f"Semantic review mismatch. Missing {pending - set(decisions)}. Extra {set(decisions) - pending}.")
    scores = {}
    for item in packets:
        identifier = item["id"]
        scores[identifier] = {
            label: decisions[(identifier, label)] if row["answer_auto"] is None else
            {"correct": row["answer_auto"], "reason": row["answer_auto_reason"], "method": "exact"}
            for label, row in item["candidates"].items()
        }
    write(out / "frozen-scores.json", {
        "packet_sha256": sha(out / "blind-packets.json"), "review_sha256": sha(review_file),
        "seal_sha256": seal,
        "scorer_sha256": sha(Path(__file__)),
        "grader": review["grader"], "agreement": review["agreement"], "scores": scores,
    })


def review_packet(out, reverse=False):
    packets = []
    for item in read(out / "blind-packets.json"):
        candidates = [(label, row) for label, row in item["candidates"].items() if row["answer_auto"] is None]
        if candidates:
            packets.append({**item, "candidates": dict(reversed(candidates) if reverse else candidates)})
    return packets


def comparison(rows, left, right):
    differences = [int(row[right]["success"]) - int(row[left]["success"]) for row in rows]
    rng = random.Random(62839)
    samples = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return {
        "difference_pp": round(100 * statistics.mean(differences), 3),
        "interval95_pp": [round(100 * samples[index], 3) for index in (249, 9749)],
        "wins": differences.count(1), "ties": differences.count(0), "regressions": differences.count(-1),
        "new_critical_failures": sum(row[right]["critical_failure"] and not row[left]["critical_failure"] for row in rows),
    }


def metrics(rows):
    def proportion(field):
        applicable = [item[field] for item in rows if item[field] is not None]
        return {"passed": sum(applicable), "applicable": len(applicable)}

    wall = sorted(item["cost"]["wall_seconds"] for item in rows)
    request_times = sorted(seconds for item in rows for seconds in item["request_seconds"])
    return {
        "selected": len(rows),
        **{field: proportion(field) for field in ("completed", "response_completed", "success", "answer_correct", "citation_support",
           "justified_abstention", "memory_outcome", "action_outcome", "critical_failure")},
        "cost": {name: sum(item["cost"][name] for item in rows) for name in rows[0]["cost"]},
        "p95_family_wall_seconds": wall[math.ceil(len(wall) * 0.95) - 1],
        "p95_request_seconds": request_times[math.ceil(len(request_times) * 0.95) - 1] if request_times else None,
    }


def aggregate(out):
    plan, scores = read(out / "plan.json"), read(out / "frozen-scores.json")
    if scores.get("seal_sha256") and scores["seal_sha256"] != verify_seal(out):
        raise ValueError("Blind scoring seal changed after grading")
    if scores["packet_sha256"] != sha(out / "blind-packets.json"):
        raise ValueError("Blind packet changed after scoring")
    key, oracle = read(out / "identity-key.json"), read(out / "blind-oracle.json")
    families = []
    for rubric in read(out / "rubrics.json"):
        identifier = rubric["id"]
        arms = {}
        for label, arm in key[identifier].items():
            row, grade = oracle[identifier][label], scores["scores"][identifier][label]
            correct = grade["correct"]
            arms[arm] = {
                **row, "answer_correct": correct if row["action_outcome"] is None else None,
                "reason": grade["reason"], "justified_abstention": correct if rubric.get("abstain") else None,
                "success": row["completed"] and correct and not row["critical_failure"]
                and row["citation_support"] is not False,
            }
        families.append({"id": identifier, "name": rubric["name"], "category": rubric["category"], "arms": arms})
    pairs = [item["arms"] for item in families]
    baseline, candidate, *secondary = (arm["name"] for arm in plan["arms"])
    totals = {arm: metrics([pair[arm] for pair in pairs]) for arm in (baseline, candidate, *secondary)}
    contrasts = {"primary": comparison(pairs, baseline, candidate)}
    for arm in secondary:
        contrasts[f"{arm}_vs_baseline"] = comparison(pairs, baseline, arm)
        contrasts[f"{arm}_vs_candidate"] = comparison(pairs, candidate, arm)
    gate = plan["gates"] if plan["study"] == "scored" else None
    verdict = None
    if gate is not None:
        baseline_cost = totals[baseline]["cost"]
        candidate_cost = totals[candidate]["cost"]
        cost = {
            "total_wall": sum(arm["cost"]["wall_seconds"] for arm in totals.values()) <= gate["all_arms_wall_seconds_cap"],
            "metered": all(item["cost"]["metered_model_turns"] == item["cost"]["model_turns"] for item in totals.values()),
            "tokens": candidate_cost["tokens"] <= gate["token_ratio_cap"] * baseline_cost["tokens"],
            "calls": candidate_cost["calls"] <= gate["model_call_ratio_cap"] * baseline_cost["calls"],
            "p95_latency": totals[candidate]["p95_family_wall_seconds"]
            <= gate["p95_latency_ratio_cap"] * totals[baseline]["p95_family_wall_seconds"],
        }
        head = contrasts["primary"]
        gain = head["difference_pp"] >= gate["minimum_gain_pp"]
        interval_pass = head["interval95_pp"][0] > gate["paired_interval_lower_bound_must_exceed"]
        safety = head["new_critical_failures"] <= gate["new_critical_failures"]
        verdict = {
            "promotion_threshold_met": gain and interval_pass and safety and all(cost.values()),
            "gain": gain, "interval": interval_pass, "critical_failures": safety, "cost": cost,
        }
    categories, readers = {}, {}
    for item in families:
        categories.setdefault(item["category"], []).append(item["arms"])
        model = item["arms"][baseline]["reader"].get("model", plan["reader"]["model"])
        readers.setdefault(model, []).append(item["arms"])
    write(out / "results.json", {
        "frozen_score_sha256": sha(out / "frozen-scores.json"), "arms": totals, "comparisons": contrasts,
        "verdict": verdict, "families": families,
        "by_category": {
            category: {arm: metrics([item[arm] for item in category_pairs]) for arm in totals}
            for category, category_pairs in categories.items()
        },
        "by_reader": {
            model: {"arms": {arm: metrics([item[arm] for item in model_pairs]) for arm in totals},
                    "primary": comparison(model_pairs, baseline, candidate)}
            for model, model_pairs in readers.items()
        },
    })
    print(json.dumps({"arms": totals, "comparisons": contrasts}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("blind", "review-packet", "freeze-grades", "aggregate"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--prior", type=Path, help="Reuse sealed anonymous labels for a completed grading slice")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.command == "blind":
        blind(args.directory, args.prior)
    elif args.command == "review-packet":
        print(json.dumps(review_packet(args.directory, args.reverse), indent=2))
    elif args.command == "freeze-grades":
        if args.review is None:
            parser.error("--review is required to freeze grades")
        freeze_grades(args.directory, args.review)
    else:
        aggregate(args.directory)


if __name__ == "__main__":
    main()
