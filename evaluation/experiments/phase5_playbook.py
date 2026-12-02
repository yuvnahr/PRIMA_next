"""Opt-in replay contracts over verified procedural memory records."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

from config.frozen_json import fingerprint
from memory.memory_note import MemoryNote
from memory.memory_types import MemoryType

State = dict[str, int | str | bool]


@dataclass(frozen=True, slots=True)
class ReplayContract:
    version: int
    family: str
    construction_case: str
    source_id: str
    source_fingerprint: str
    receipt_ids: tuple[str, ...]
    applicability: tuple[tuple[str, str], ...]
    operations: tuple[str, ...]
    expected_state: tuple[tuple[str, int | str | bool], ...]
    known_failure_conditions: tuple[str, ...]

    @classmethod
    def from_record(
        cls, note: MemoryNote, *, family: str, construction_case: str, applicability: dict[str, str],
        expected_state: State, known_failure_conditions: tuple[str, ...], version: int = 1,
    ) -> ReplayContract:
        receipts = note.context.get("tool_receipt_ids")
        operations = note.context.get("tool_names")
        if (
            note.memory_type is not MemoryType.PROCEDURAL or note.context.get("verified_success") is not True
            or note.context.get("source") != "verified_tool_execution" or note.context.get("superseded")
            or not isinstance(receipts, (list, tuple)) or not isinstance(operations, (list, tuple))
            or not 1 <= len(receipts) == len(operations) <= 3
            or not all(isinstance(value, str) and value for value in (*operations, *receipts))
            or len(set(receipts)) != len(receipts)
            or not family or not construction_case or not applicability or not expected_state or version < 1
        ):
            raise ValueError("Replay candidates require a verified source, bounded operations and observable conditions")
        return cls(version, family, construction_case, note.id, _source_fingerprint(note), tuple(receipts),
                   tuple(sorted(applicability.items())), tuple(operations), tuple(sorted(expected_state.items())),
                   known_failure_conditions)

    def applies(self, family: str, environment: dict[str, str], source: MemoryNote | None) -> bool:
        return (family == self.family and source is not None and not source.context.get("superseded")
                and _source_fingerprint(source) == self.source_fingerprint
                and all(environment.get(key) == value for key, value in self.applicability))

    async def verify(
        self, *, case_id: str, family: str, environment: dict[str, str], source: MemoryNote | None,
        expected_state: State,
        sandbox: Callable[[tuple[str, ...]], Awaitable[State]],
    ) -> ReplayEvidence:
        if not case_id or case_id == self.construction_case:
            raise ValueError("Use a separate construction-verification case for replay")
        identity = fingerprint(asdict(self))
        expected_fingerprint = fingerprint(dict(self.expected_state))
        if not self.applies(family, environment, source) or fingerprint(expected_state) != expected_fingerprint:
            return ReplayEvidence(case_id, identity, 0, 0, 1, "source, applicability or declared postcondition mismatch")
        observed = await sandbox(self.operations)
        succeeded = fingerprint(observed) == expected_fingerprint
        return ReplayEvidence(case_id, identity, int(succeeded), int(not succeeded), 0,
                              None if succeeded else "postcondition mismatch")


@dataclass(frozen=True, slots=True)
class ReplayEvidence:
    case_id: str
    contract_fingerprint: str
    verified_successes: int
    failed_replays: int
    blocked_replays: int
    failure_hypothesis: str | None

    def promotion_eligible(self, contract: ReplayContract) -> bool:
        return (self.contract_fingerprint == fingerprint(asdict(contract)) and self.verified_successes == 1
                and self.failed_replays == 0 and self.blocked_replays == 0)


def _source_fingerprint(note: MemoryNote) -> str:
    lineage = note.lineage.to_dict()
    # Appending descendants does not change the evidence from which the source was derived.
    lineage.pop("child_ids")
    return fingerprint([note.id, note.content, note.memory_type.value, note.context, lineage])
