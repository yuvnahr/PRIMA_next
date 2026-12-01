"""Opt-in point-in-time selection over explicitly annotated memory notes."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from memory.memory_note import MemoryNote
from memory.memory_repository import MemoryRepository
from memory.retrieval.retrieval_request import RetrievalRequest, observation_time


class EvidenceKind(StrEnum):
    USER_EVIDENCE = "user_evidence"
    OBSERVED_EXPERIENCE = "observed_experience"
    UNSUPPORTED_ASSERTION = "unsupported_assertion"
    DERIVED_BELIEF = "derived_belief"


class DateStatus(StrEnum):
    EXPLICIT = "explicit"
    INFERRED_VERIFIED = "inferred_verified"
    INFERRED_UNVERIFIED = "inferred_unverified"
    AMBIGUOUS = "ambiguous"
    MISSING = "missing"


DIRECT = {EvidenceKind.USER_EVIDENCE, EvidenceKind.OBSERVED_EXPERIENCE}
DATED = {DateStatus.EXPLICIT, DateStatus.INFERRED_VERIFIED}
TEMPORAL_EVIDENCE_FIELD = "temporal_evidence_v1"


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class TemporalEvidence:
    """Dates are UTC days with an inclusive start and exclusive end."""

    key: str
    value: str
    kind: EvidenceKind
    date_status: DateStatus
    start: date | None
    end: date | None = None
    date_span: tuple[int, int] | None = None
    corrects: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key or not isinstance(self.value, str) or not self.value:
            raise ValueError("A typed claim needs a key and value")
        if not isinstance(self.kind, EvidenceKind) or not isinstance(self.date_status, DateStatus):
            raise ValueError("Use the declared evidence kind and extraction status")
        if any(value is not None and type(value) is not date for value in (self.start, self.end)):
            raise ValueError("Effective bounds must be UTC dates")
        if self.date_status in DATED and (self.start is None or self.date_span is None):
            raise ValueError("Effective dates require a source span")
        if self.end is not None and (self.start is None or self.end <= self.start):
            raise ValueError("Effective interval must be nonempty")
        if self.corrects is not None and (not isinstance(self.corrects, str) or not self.corrects or self.kind not in DIRECT):
            raise ValueError("Only direct evidence can correct a source")

    def applies(self, day: date) -> bool:
        return (self.date_status in DATED and self.start is not None and self.start <= day
                and (self.end is None or day < self.end))


def annotate(note: MemoryNote, claim: TemporalEvidence, *,
             parents: Mapping[str, MemoryNote] | None = None) -> MemoryNote:
    """Attach trusted annotations outside the raw user or assistant text."""
    if not _valid_span(note.content, claim):
        raise ValueError("Date span must match the raw source")
    if any(key != parent.id for key, parent in (parents or {}).items()):
        raise ValueError("Parent identity must match its source")
    parent_hashes = {key: source_hash(parent.content) for key, parent in (parents or {}).items()}
    if claim.kind is EvidenceKind.DERIVED_BELIEF and (
        not parent_hashes or set(parent_hashes) != set(note.lineage.parent_ids) or note.id in parent_hashes
    ):
        raise ValueError("A derived belief needs distinct recorded parent sources")
    if claim.kind is not EvidenceKind.DERIVED_BELIEF and (parent_hashes or note.lineage.parent_ids):
        raise ValueError("Derived content cannot be labeled as direct evidence")
    payload = {**asdict(claim), "kind": claim.kind.value, "date_status": claim.date_status.value,
               "start": claim.start.isoformat() if claim.start is not None else None,
               "end": claim.end.isoformat() if claim.end is not None else None,
               "date_span": list(claim.date_span) if claim.date_span is not None else None,
               "source_sha256": source_hash(note.content), "parents": parent_hashes}
    return replace(note, context={**note.context, TEMPORAL_EVIDENCE_FIELD: payload})


def _valid_span(text: str, claim: TemporalEvidence) -> bool:
    if claim.date_span is None:
        return True
    if len(claim.date_span) != 2:
        return False
    start, end = claim.date_span
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        return False
    span = text[start:end].strip()
    if claim.date_status is DateStatus.EXPLICIT:
        return claim.start is not None and span == claim.start.isoformat()
    return bool(span)


def _claim(note: MemoryNote) -> TemporalEvidence | None:
    row: Any = note.context.get(TEMPORAL_EVIDENCE_FIELD)
    if not isinstance(row, dict) or row.get("source_sha256") != source_hash(note.content):
        return None
    try:
        span = tuple(row["date_span"]) if row["date_span"] is not None else None
        claim = TemporalEvidence(row["key"], row["value"], EvidenceKind(row["kind"]), DateStatus(row["date_status"]),
                                 date.fromisoformat(row["start"]) if row["start"] else None,
                                 date.fromisoformat(row["end"]) if row["end"] else None, span, row["corrects"])
        return claim if _valid_span(note.content, claim) else None
    except (KeyError, TypeError, ValueError):
        return None


def _corrected_sources(
    direct: dict[str, tuple[MemoryNote, TemporalEvidence]],
) -> dict[str, tuple[MemoryNote, TemporalEvidence]]:
    corrected = set()
    for note, claim in direct.values():
        prior = direct.get(claim.corrects or "")
        if prior is not None and claim.key == prior[1].key and _observed(note) > _observed(prior[0]):
            corrected.add(prior[0].id)
    return {key: row for key, row in direct.items() if key not in corrected}


def _observed(note: MemoryNote) -> datetime:
    value = note.context.get("source_timestamp", note.timestamp)
    if note.context.get("timestamp_precision") == "date":
        value = str(value)[:10]
    return observation_time(value, end_of_day=True)


def active_evidence(repository: MemoryRepository, session_id: str, observed_through: datetime) -> dict[str, TemporalEvidence]:
    """Return auditable claims whose source and direct provenance still exist."""
    if not session_id:
        raise ValueError("Evidence requires an explicit session scope")
    view = RetrievalRequest("", reference_time=observed_through).as_of_view(repository)
    rows = {note.id: (note, claim) for note in view.list()
            if note.context.get("source_conversation_id") == session_id and not note.context.get("superseded")
            and (claim := _claim(note)) is not None}
    direct = _corrected_sources({key: (note, claim) for key, (note, claim) in rows.items()
                                 if claim.kind in DIRECT and not note.lineage.parent_ids})
    active = {key: claim for key, (_, claim) in direct.items()}
    for key, (note, claim) in rows.items():
        if claim.kind is EvidenceKind.UNSUPPORTED_ASSERTION:
            active[key] = claim
        elif claim.kind is EvidenceKind.DERIVED_BELIEF:
            parents = note.context[TEMPORAL_EVIDENCE_FIELD].get("parents")
            if (isinstance(parents, dict) and parents and set(parents) == set(note.lineage.parent_ids)
                    and all(parent_id in direct and sha == source_hash(direct[parent_id][0].content)
                            for parent_id, sha in parents.items())):
                active[key] = claim
    return active


def time_valid_sources(repository: MemoryRepository, session_id: str, key: str,
                       observed_through: datetime, effective_on: date | None) -> tuple[str, ...]:
    """Abstain when the target date is unknown or direct sources contradict."""
    if effective_on is None:
        return ()
    matching = {source: claim.value for source, claim in active_evidence(repository, session_id, observed_through).items()
                if claim.kind in DIRECT and claim.key == key and claim.applies(effective_on)}
    return tuple(sorted(matching)) if len(set(matching.values())) == 1 else ()
