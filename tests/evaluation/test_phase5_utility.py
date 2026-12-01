"""E11 logs normalized exposure before using reward as a ranking feature."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from statistics import quantiles
from time import perf_counter

from evaluation.experiments.research_protocol import action_outcomes


@dataclass(frozen=True)
class Candidate:
    id: str
    relevance: float
    trusted: bool
    local: bool
    state_change: tuple[str, str]


CANDIDATES = (
    Candidate("obsolete-color", .95, True, True, ("color", "orange")),
    Candidate("current-color", .90, True, True, ("color", "green")),
    Candidate("destination", .85, True, True, ("shelf", "top")),
    Candidate("other-scope", 1.0, True, False, ("shelf", "bottom")),
    Candidate("unverified-feedback", 1.0, False, True, ("shelf", "middle")),
    Candidate("unrelated", .10, True, True, ("badge", "silver")),
)
EXPECTED_STATE = {"color": "green", "shelf": "top"}


def test_exposure_and_family_normalization_precede_utility_ranking(record_property):
    eligible = tuple(row for row in CANDIDATES if row.relevance >= .8 and row.trusted and row.local)
    rewards, exposures = Counter(), Counter()
    elapsed = []
    chronology = []

    def dispatch(rows):
        return dict(row.state_change for row in rows)

    for rows in combinations(eligible, 2):
        observed = dispatch(rows)
        chronology.append(observed)
        success = action_outcomes([observed], EXPECTED_STATE)["final_solved"]
        started = perf_counter()
        for row in rows:
            exposures["restock", row.id] += 1
            rewards["restock", row.id] += int(success)
        elapsed.append(perf_counter() - started)
    rates = {key: rewards[key] / count for key, count in exposures.items()}
    assert len(rates) == 3 and set(exposures.values()) == {2}
    assert action_outcomes([dispatch(eligible[:1]), dispatch(eligible[1:2]), dispatch(eligible[2:])],
                           EXPECTED_STATE)["ever_solved"] is False

    def rank(family, use_utility):
        return sorted(eligible, key=lambda row: (-rates.get((family, row.id), 0) if use_utility else 0,
                                                 -row.relevance, row.id))[:2]

    arms = {}
    for family in ("restock", "previously-unseen-family"):
        arms[family] = {arm: action_outcomes([dispatch(rank(family, active))], EXPECTED_STATE)
                        for arm, active in (("static", False), ("single_step", True))}
    assert not arms["restock"]["static"]["final_solved"] and arms["restock"]["single_step"]["final_solved"]
    assert arms["previously-unseen-family"]["static"] == arms["previously-unseen-family"]["single_step"]
    chronological = action_outcomes(chronology, EXPECTED_STATE)
    assert (chronological["first_solved"], chronological["final_solved"], chronological["ever_solved"]) == (False, True, True)
    record_property("phase5_utility", json.dumps({
        "exposure_probability": 2 / 3, "arms": arms, "chronological": chronological,
        "counts": {key[1]: {"exposed": count, "successes": rewards[key], "rate": rates[key]}
                   for key, count in exposures.items()},
        "p95_update_seconds": quantiles(elapsed, n=20, method="inclusive")[-1],
    }, sort_keys=True))
