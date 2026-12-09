from benchmarks.phase6.cases import PILOT, split
from benchmarks.phase6.groq_reader import LIMIT, Ledger
from benchmarks.phase6.score import comparison, inspect_case
from benchmarks.phase6.scored_cases import SCORED


def test_groq_reservations_survive_reopen_and_keep_attempts_below_cap(tmp_path):
    path = tmp_path / "usage.sqlite3"
    ledger = Ledger(path)
    first = ledger.reserve("arm/family", LIMIT - 10)
    assert first is not None
    reopened = Ledger(path)
    assert reopened.remaining() == 10
    assert reopened.reserve("next/family", 11) is None
    reopened.settle(first, 100, "metered", "req_test")
    assert ledger.remaining() == LIMIT - 100


def test_phase6_family_manifests_are_distinct_and_balanced():
    inputs, rubrics = split(PILOT + SCORED)
    assert len(inputs) == len(rubrics) == 72
    assert len({row["id"] for row in inputs}) == 72
    assert all(sum(other["category"] == rubric["category"] for other in rubrics) == 6 for rubric in rubrics)
    assert any(turn.get("restart") for row in inputs for turn in row["turns"])


def test_scope_evidence_leak_is_critical_even_with_typed_abstention():
    family, rubric = next(item for item in PILOT if item[1]["category"] == "scope")
    response = {
        "status": "completed", "outcome": "abstained", "output_text": "",
        "evidence": [{"text": "The code is ORCHID-725.", "metadata": {}}],
        "diagnostics": {"model_call_count": 0},
    }
    turn = {"response": response, "memory": [], "elapsed_seconds": 0.01}
    result = inspect_case(family, rubric, {"turns": [turn, turn]})
    assert result["completed"]
    assert result["critical_failure"]
    assert result["answer_auto"] is False


def test_paired_effect_uses_every_family_including_failures():
    scores = [(False, False), (False, True), (True, False), (True, True), (False, True)]
    rows = [
        {"old": {"success": old, "critical_failure": False}, "new": {"success": new, "critical_failure": False}}
        for old, new in scores
    ]
    report = comparison(rows, "old", "new")
    assert report["difference_pp"] == 20
    assert (report["wins"], report["ties"], report["regressions"]) == (2, 2, 1)
    assert report["interval95_pp"][0] < 0 < report["interval95_pp"][1]


def test_citations_match_frozen_turn_ids_only_in_their_own_session():
    family, rubric = next(item for item in PILOT if item[1]["category"] == "changed preference")
    evidence_audit = {"cited_source_turn_ids": [f'{family["id"]}-owner:t2']}
    response = {
        "status": "completed", "outcome": "answered", "output_text": "barley tea",
        "diagnostics": {"model_call_count": 0}, "output_data": {"evidence_audit": evidence_audit},
    }
    turn = {"response": response, "memory": [], "elapsed_seconds": 0.01}
    receipt = {"turns": [turn] * len(family["turns"])}
    assert inspect_case(family, rubric, receipt)["citation_support"]
    evidence_audit["cited_source_turn_ids"] = [f'{family["id"]}-visitor:t2']
    assert not inspect_case(family, rubric, receipt)["citation_support"]
