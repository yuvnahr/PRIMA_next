import json
import time
from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from memory.graph.graph_edge import GraphEdge
from memory.graph.graph_node import GraphNode
from memory.graph.graph_repository import GraphRepository
from memory.memory_lineage import MemoryLineage
from memory.memory_note import MemoryNote
from memory.memory_repository import InMemoryMemoryRepository
from memory.memory_types import MemoryLevel, MemoryType
from memory.retrieval.source_expansion import (
    NavigationSummary,
    SourceSpan,
    expand_sources,
    neighboring_turns,
    paragraph_spans,
)
from memory.retrieval.structural_ranking import StructuralRanking
from memory.retrieval.temporal_evidence import (
    DIRECT,
    DateStatus,
    EvidenceKind,
    TemporalEvidence,
    active_evidence,
    annotate,
    time_valid_sources,
)


def _day(value: int) -> date:
    return date(2026, 11, value)


def _clock(value: int) -> datetime:
    return datetime(2026, 11, value, 12, tzinfo=UTC)


def _note(key: str, text: str, observed: int = 1, *, session: str = "s1", speaker: str = "Mira",
          keywords: tuple[str, ...] = (), parent_ids: tuple[str, ...] = ()) -> MemoryNote:
    return MemoryNote(key, MemoryType.EPISODIC, MemoryLevel.EPISODIC_EVENT, text, (), _clock(observed),
                      context={"source_conversation_id": "timeline", "source_session_id": session,
                               "source_turn_id": key, "speaker": speaker},
                      lineage=MemoryLineage(parent_ids=parent_ids), retrieval_metadata={"keywords": list(keywords)})


def _annotation(source: str, key: str, value: str, observed: int, start: int, end: int | None = None, *,
                kind: EvidenceKind = EvidenceKind.USER_EVIDENCE, corrects: str | None = None) -> MemoryNote:
    raw_date = _day(start).isoformat()
    note = _note(source, f"{raw_date} {key} = {value}", observed)
    return annotate(note, TemporalEvidence(key, value, kind, DateStatus.EXPLICIT, _day(start),
                                           _day(end) if end else None, (0, len(raw_date)), corrects))


@pytest.fixture
def timeline() -> InMemoryMemoryRepository:
    repo = InMemoryMemoryRepository()
    evidence = [
        _annotation("red", "color", "red", 2, 1, 10),
        _annotation("blue", "color", "blue", 10, 10, 18),
        _annotation("green", "color", "green", 18, 18),
        _annotation("past-report", "recital", "North Hall", 23, 4, 5),
        _annotation("future-plan", "appointment", "Annex 2", 12, 28, 29),
        _annotation("old-site", "work", "South", 5, 5),
        _annotation("other-site", "work", "East", 12, 5),
        _annotation("assertion-a", "vehicle", "snowmobile", 5, 5, kind=EvidenceKind.UNSUPPORTED_ASSERTION),
        _annotation("assertion-b", "vehicle", "snowmobile", 6, 5, kind=EvidenceKind.UNSUPPORTED_ASSERTION),
    ]
    for status in (DateStatus.AMBIGUOUS, DateStatus.INFERRED_UNVERIFIED, DateStatus.INFERRED_VERIFIED):
        note = _note(status.value, "The day after the agreed rehearsal.", 7)
        evidence.append(annotate(note, TemporalEvidence(status.value, "rehearsal", EvidenceKind.USER_EVIDENCE,
                                                        status, None if status is DateStatus.AMBIGUOUS else _day(8), date_span=(0, 13))))
    for note in evidence:
        repo.add(MemoryNote.from_record(note.to_record()))
    return repo


@pytest.mark.parametrize(("key", "as_of", "effective", "gold"), [
    pytest.param("color", 25, 8, ("red",), id="past-preference-retained"),
    pytest.param("color", 25, 15, ("blue",), id="intermediate-preference-retained"),
    pytest.param("color", 25, 25, ("green",), id="second-preference-change"),
    pytest.param("recital", 20, 4, (), id="late-report-unavailable"),
    pytest.param("recital", 25, 4, ("past-report",), id="late-report-historic-effective-time"),
    pytest.param("appointment", 15, 28, ("future-plan",), id="preannounced-future-appointment"),
    pytest.param("appointment", 9, 28, (), id="appointment-not-observed-yet"),
    pytest.param("work", 10, 7, ("old-site",), id="contradiction-not-observed-yet"),
    pytest.param("work", 20, 7, (), id="observed-contradiction-abstains"),
    pytest.param("vehicle", 20, 10, (), id="repeated-assertion-cannot-corroborate"),
    pytest.param("ambiguous", 20, 8, (), id="ambiguous-date-abstains"),
    pytest.param("inferred_unverified", 20, 8, (), id="unverified-date-abstains"),
    pytest.param("inferred_verified", 20, 8, ("inferred_verified",), id="verified-inference-keeps-span"),
    pytest.param("color", 25, None, (), id="missing-query-time-abstains"),
])
def test_point_in_time_sources(timeline, key, as_of, effective, gold, record_property) -> None:
    scoped = active_evidence(timeline, "timeline", _clock(as_of))
    recent = sorted((note for note in timeline.list() if (claim := scoped.get(note.id)) is not None
                     and claim.kind in DIRECT and claim.key == key), key=lambda note: (-note.timestamp.timestamp(), note.id))
    baseline = (recent[0].id,) if recent else ()
    selected = time_valid_sources(timeline, "timeline", key, _clock(as_of), _day(effective) if effective else None)
    record_property("matched_source_result", json.dumps({"recent": baseline, "time_valid": selected, "gold": gold}))
    assert selected == gold


def test_source_correction_invalidates_only_dependent_beliefs(timeline: InMemoryMemoryRepository) -> None:
    direct = _annotation("tool-receipt", "parcel", "ready", 3, 3, kind=EvidenceKind.OBSERVED_EXPERIENCE)
    belief = annotate(_note("belief", "Probably shipped", 4, parent_ids=(direct.id,)),
                      TemporalEvidence("parcel", "probably shipped", EvidenceKind.DERIVED_BELIEF, DateStatus.MISSING, None),
                      parents={direct.id: direct})
    echo = annotate(_note("belief-echo", "Shipped?", 5, parent_ids=(belief.id,)),
                    TemporalEvidence("parcel", "shipped", EvidenceKind.DERIVED_BELIEF, DateStatus.MISSING, None),
                    parents={belief.id: belief})
    correction = _annotation("correction", "parcel", "waiting", 7, 3, corrects=direct.id)
    for note in (direct, belief, echo, correction):
        timeline.add(note)
    earlier = active_evidence(timeline, "timeline", _clock(6))
    assert earlier["tool-receipt"].kind is EvidenceKind.OBSERVED_EXPERIENCE
    assert earlier["belief"].kind is EvidenceKind.DERIVED_BELIEF
    assert "belief-echo" not in earlier
    after = active_evidence(timeline, "timeline", _clock(8))
    assert not {"tool-receipt", "belief", "belief-echo"} & after.keys()
    assert "red" in after
    assert timeline.get(direct.id) == direct
    assert time_valid_sources(timeline, "timeline", "parcel", _clock(8), _day(4)) == ("correction",)
    timeline.update(replace(correction, content="Unreviewed update"))
    assert "correction" not in active_evidence(timeline, "timeline", _clock(8))
    timeline.delete(direct.id, direct.memory_type)
    assert "belief" not in active_evidence(timeline, "timeline", _clock(8))
    assert not active_evidence(timeline, "different timeline", _clock(8))


def test_bad_explicit_date_span_refused() -> None:
    note = _note("bad", "2026-11-19")
    with pytest.raises(ValueError, match="span"):
        annotate(note, TemporalEvidence("date", "bad", EvidenceKind.USER_EVIDENCE, DateStatus.EXPLICIT, _day(18),
                                        date_span=(0, 10)))


def test_structural_ranking_is_matched_bounded_and_rebuilds_after_retraction() -> None:
    graph = GraphRepository()
    eligible = ["seed", "bridge", "fact", "hub", *(f"x{index}" for index in range(310))]
    for key in [*eligible, "other-scope"]:
        graph.add_node(GraphNode(key, key))
    graph.add_edge(GraphEdge("seed", "bridge", "shared_context", 1.0))
    graph.add_edge(GraphEdge("bridge", "fact", "shared_context", 1.0))
    graph.add_edge(GraphEdge("hub", "other-scope", "shared_context", 1.0))
    for key in eligible[4:]:
        graph.add_edge(GraphEdge("hub", key, "shared_context", 0.3))
    pool = ["seed", "hub", "fact", "bridge", "other-scope"]
    ranks = StructuralRanking(graph, eligible).compare(pool)
    assert ranks.graph_off == ("seed", "hub", "fact", "bridge")
    assert set(ranks.graph_off) == set(ranks.degree) == set(ranks.pagerank)
    assert ranks.nodes <= 100 and ranks.edges <= 300 and ranks.visits <= 300
    assert ranks.capped
    graph.remove_node("bridge")
    after = StructuralRanking(graph, [key for key in eligible if key != "bridge"]).compare(pool)
    assert "bridge" not in after.pagerank
    assert "other-scope" not in after.pagerank


def test_reversible_expansion_preserves_quotes_and_retracts_changed_sources() -> None:
    first = _note("first", 'I wrote  "no AX-7" on 2026-11-18.\n\nKeep the comma, please.', keywords=("AX-7", "quote"))
    next_turn = _note("next", "The AX-70 reference is superseded.", speaker="Jon", keywords=("AX-70",))
    outside = _note("outside", "Other session: AX-7 yes.", session="s2")
    eligible = {note.id: note for note in (first, next_turn, outside)}
    spans = neighboring_turns([first, next_turn, outside], 1)
    assert [item.source_id for item in spans] == ["first", "next"]
    assert [(item.session, item.speaker) for item in spans] == [("s1", "Mira"), ("s1", "Jon")]
    assert "".join(item.resolve(eligible) or "" for item in paragraph_spans(first)) == first.content

    summary = NavigationSummary("Mira and Jon discussed references.", spans)
    assert "AX-7" not in (summary.valid_text(eligible) or "")
    count = lambda text: len(text.split())  # noqa: E731
    expanded = expand_sources(summary, "Quote AX-7", eligible, count, token_budget=32)
    assert expanded.supplied == ((spans[0], first.content),)
    assert expanded.source_reads == 1 and 0 < expanded.tokens <= 32 and not expanded.capped
    assert expanded.tokens == count(expanded.text())
    assert '  "no AX-7"' in expanded.supplied[0][1]
    capped = expand_sources(summary, "AX-7", eligible, count, token_budget=6)
    assert capped.capped and capped.tokens == 6 and capped.source_reads == 1 and not capped.supplied
    eligible[first.id] = replace(first, content="Corrected: AX-7 was not the reference.")
    assert summary.valid_text(eligible) is None
    assert expand_sources(summary, "AX-7", eligible, count).supplied == ()
    del eligible[first.id]
    assert expand_sources(summary, "AX-7", eligible, count).source_reads == 0
    assert SourceSpan.capture(next_turn).resolve(eligible) == next_turn.content


@pytest.mark.parametrize(("query", "raw", "other", "summary_text", "terms", "exact"), [
    pytest.param("Which locker code?", "The locker code is A19-004.", "Please write the pickup details.",
                 "Mira gave a pickup detail.", "locker code", "A19-004", id="identifier"),
    pytest.param("Was ZX-3 booked?", "I did not book ZX-3.", "I booked ZX-30.",
                 "Mira discussed the booking.", "ZX-3 book", "did not book ZX-3", id="negation"),
    pytest.param("Quote the placard", 'Placard: "Keep  three spaces, please."',
                 "The meeting is later.", "Mira described the placard.", "placard exact",
                 '"Keep  three spaces, please."', id="literal-quotation"),
    pytest.param("Current gate?", "Current gate is Four. Gate Two was superseded.", "Yesterday I said gate Two.",
                 "Mira revised the gate.", "current gate", "Current gate is Four", id="superseded-detail"),
    pytest.param("What did Mira say about the dispute?", "Mira stated plate BLUE-43, then Jon contradicted her.",
                 "Jon claims BLUE-34.", "The speakers disagree on the plate.", "Mira dispute plate",
                 "Mira stated plate BLUE-43", id="attributed-contradiction"),
    pytest.param("What does 'it' refer to?", "The chrysoprase compass points north.",
                 "It belonged to her aunt.", "The discussion concerned an inherited object.", "refer compass",
                 "chrysoprase compass", id="reference-bridge"),
])
def test_matched_context_fixture(query, raw, other, summary_text, terms, exact, record_property) -> None:
    answer = _note("r", raw, keywords=tuple(terms.split()))
    anchor = _note("a", other, speaker="Jon", keywords=("anchor",))
    outside = _note("x", "Unrelated context.", session="s2")
    eligible = {item.id: item for item in (answer, anchor, outside)}
    all_turns = [answer, anchor, outside]
    built = time.perf_counter()
    within = neighboring_turns(all_turns, 1)
    summary = NavigationSummary(summary_text, within)
    build_seconds = time.perf_counter() - built
    budget = 40

    def token_count(text: str) -> int:
        return len(text.split())

    def render(spans) -> str:
        parts: list[str] = []
        for item in spans:
            text = item.resolve(eligible)
            if text is not None and token_count("".join(parts) + item.render(text)) <= budget:
                parts.append(item.render(text))
        return "".join(parts)

    expanded = expand_sources(summary, query, eligible, token_count, token_budget=budget)
    arms = {
        "single": render((SourceSpan.capture(anchor),)),
        "neighbor": render(within),
        "structural": render(tuple(part for item in all_turns[:2] for part in paragraph_spans(item))),
        "fixed_summary": f"[navigation] {summary.valid_text(eligible)}\n",
        "expanded": expanded.text(),
        "full_history": render(tuple(SourceSpan.capture(item) for item in all_turns)),
    }
    outcomes = {key: {"exact_present": exact in text, "tokens": token_count(text)} for key, text in arms.items()}
    record_property("matched_context_result", json.dumps({"arms": outcomes, "reads": expanded.source_reads,
                    "summary_link_build_seconds": build_seconds,
                    "expansion_seconds": expanded.elapsed_seconds, "capped": expanded.capped}))
    assert all(outcome["tokens"] <= budget for outcome in outcomes.values())
    assert outcomes["neighbor"]["exact_present"] and outcomes["expanded"]["exact_present"]
    assert not outcomes["fixed_summary"]["exact_present"]
    assert expanded.source_reads <= 2


def test_temporal_correction_withdraws_old_navigation_view() -> None:
    repo = InMemoryMemoryRepository()
    originals = (
        _annotation("old", "locker", "AX-90", 3, 3),
        _annotation("corrected", "locker", "AX-91", 6, 3, corrects="old"),
    )
    for row in originals:
        repo.add(row)
    span = SourceSpan.capture(originals[0])
    summary = NavigationSummary("Locker details", (span,))
    count = lambda text: len(text.split())  # noqa: E731
    earlier_ids = active_evidence(repo, "timeline", _clock(5))
    later_ids = active_evidence(repo, "timeline", _clock(7))
    earlier = {row.id: row for row in repo.list() if row.id in earlier_ids}
    later = {row.id: row for row in repo.list() if row.id in later_ids}
    assert expand_sources(summary, "locker", earlier, count).supplied == ((span, originals[0].content),)
    assert expand_sources(summary, "locker", later, count).supplied == ()
    assert time_valid_sources(repo, "timeline", "locker", _clock(7), _day(4)) == ("corrected",)
    assert repo.get("old") == originals[0]
