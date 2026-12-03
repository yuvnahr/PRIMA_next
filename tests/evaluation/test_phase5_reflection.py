"""E9 paired correction instrumentation with frozen evidence and a deterministic reader."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from statistics import quantiles
from time import perf_counter
from types import SimpleNamespace

from config.frozen_json import fingerprint
from evaluation.experiments.research_protocol import blind_order
from reasoning.models import AnswerResult, EvidenceItem, ReasoningBudget, SufficiencyStatus
from reasoning.reflection_advisor import ReflectionAction, ReflectionAdvice
from workflow.answer_generation import GenerationOutcome, GenerationResult
from workflow.correction_loop import CorrectionLoop
from workflow.execution_context import ExecutionContext


@dataclass(frozen=True)
class Source:
    id: str
    value: str
    authority: int


# The independent expected state is separate from the reader inputs and policies.
CASES = {
    "changed-location": ((Source("old", "red", 1), Source("current", "green", 3)), "green"),
    "verified-quantity": ((Source("reported", "three", 1), Source("inventory", "two", 3)), "two"),
    "confirmed-customer": ((Source("owner", "Mira", 3), Source("neighbor", "Ari", 1)), "Mira"),
    "historical-location": ((Source("historical", "red", 1), Source("current", "green", 3)), "red"),
    "same-value": ((Source("reported", "two", 1), Source("inventory", "two", 3)), "two"),
}


def test_paired_reflection_measures_outcome_harm_independently(record_property):
    results = {}
    for case_id, (sources, expected) in CASES.items():
        prompt = [{"memory_id": source.id, "text": source.value} for source in sources]
        evidence = tuple(EvidenceItem(src.id, src.value, src.id, "episodic", .8, 0, case_id) for src in sources)
        frozen = fingerprint([(src.id, src.value, src.authority) for src in sources])
        results[case_id] = {}
        for arm in blind_order(case_id, ["off", "on"]):
            started = perf_counter()
            first = sources[0]
            confidence = .55 if first.authority < 3 else .9
            context = ExecutionContext(
                case_id, generation_result=GenerationResult(GenerationOutcome.ANSWERED, text=first.value,
                                                             selected_source_ids=(first.id,)),
                reasoning_result=AnswerResult("", SufficiencyStatus.SUFFICIENT, confidence, evidence, 1, "fixture",
                                              ReasoningBudget()),
                prompt_evidence=prompt.copy(),
                metadata={"task_kind": "factual_qa", "reflection_enabled": arm == "on", "generation_count": 1},
            )
            loop = CorrectionLoop()
            advice = ReflectionAdvice(first.authority < 3, ReflectionAction.REGENERATE, confidence=.8)
            decision = loop.review(context, advice, "post_execution")
            if decision.proposal_accepted:
                selected = max(sources, key=lambda src: src.authority)
                context.generation_result = GenerationResult(GenerationOutcome.ANSWERED, text=selected.value,
                                                              selected_source_ids=(selected.id,))
                context.reasoning_result = replace(context.reasoning_result, confidence=.9)
                context.metadata["generation_count"] += 1
                context.output_validation = SimpleNamespace(valid=True)
                loop.complete(context)
                assert decision.accepted
            assert context.prompt_evidence == prompt
            results[case_id][arm] = {
                "ok": context.generation_result.text == expected, "calls": context.metadata["generation_count"],
                "fixture_seconds": perf_counter() - started, "evidence": frozen, "reason": decision.decision_reason,
                "confidence_delta": decision.confidence_delta,
            }
    gained = sum(not row["off"]["ok"] and row["on"]["ok"] for row in results.values())
    harmed = sum(row["off"]["ok"] and not row["on"]["ok"] for row in results.values())
    assert (gained, harmed) == (2, 1)
    assert results["historical-location"]["on"]["confidence_delta"] > 0
    p95 = {arm: quantiles([row[arm]["fixture_seconds"] for row in results.values()], n=20, method="inclusive")[-1]
           for arm in ("on", "off")}
    record_property("phase5_reflection", json.dumps({"cases": results, "corrected": gained, "newly_harmed": harmed,
                                                      "net_success": (gained - harmed) / len(results), "fixture_p95": p95},
                                                     sort_keys=True))
