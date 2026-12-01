"""Opt-in reversible context views over eligible raw turn snapshots."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from memory.memory_note import MemoryNote
from memory.retrieval.lexical_index import LexicalIndex
from memory.retrieval.temporal_evidence import source_hash


def _origin(note: MemoryNote) -> tuple[str, str, str, str]:
    context = note.context
    conversation, session, turn, speaker = (
        str(context.get(field) or "") for field in ("source_conversation_id", "source_session_id", "source_turn_id", "speaker")
    )
    return conversation, session, turn, speaker


@dataclass(frozen=True, slots=True)
class SourceSpan:
    source_id: str
    conversation: str
    session: str
    turn: str
    speaker: str
    sha256: str
    start: int
    end: int
    index_terms: str = ""

    @classmethod
    def capture(cls, note: MemoryNote, start: int = 0, end: int | None = None) -> SourceSpan:
        end = len(note.content) if end is None else end
        origin = _origin(note)
        if not all(origin) or not 0 <= start < end <= len(note.content):
            raise ValueError("A source span needs a complete turn identity and valid raw offsets")
        terms = " ".join(note.keywords)
        return cls(note.id, *origin, source_hash(note.content), start, end, terms)

    def live(self, eligible: Mapping[str, MemoryNote]) -> bool:
        note = eligible.get(self.source_id)
        return bool(note is not None and not note.context.get("superseded") and source_hash(note.content) == self.sha256
                    and _origin(note) == (self.conversation, self.session, self.turn, self.speaker)
                    and 0 <= self.start < self.end <= len(note.content))

    def resolve(self, eligible: Mapping[str, MemoryNote]) -> str | None:
        return eligible[self.source_id].content[self.start:self.end] if self.live(eligible) else None

    def render(self, raw: str) -> str:
        return f"{self.source_id}\t{self.speaker}\t{raw}\n"


def neighboring_turns(turns: Sequence[MemoryNote], position: int) -> tuple[SourceSpan, ...]:
    """Read a fixed ±1 turn window without crossing conversation/session boundaries."""
    if not 0 <= position < len(turns):
        raise IndexError(position)
    scope = _origin(turns[position])[:2]
    return tuple(SourceSpan.capture(turn) for turn in turns[max(0, position - 1):position + 2]
                 if turn.content and _origin(turn)[:2] == scope)


def paragraph_spans(note: MemoryNote) -> tuple[SourceSpan, ...]:
    """Keep contiguous raw offsets when splitting on paragraph boundaries."""
    offsets = [0, *(match.end() for match in re.finditer(r"\r?\n[ \t]*\r?\n", note.content)), len(note.content)]
    return tuple(SourceSpan.capture(note, start, end) for start, end in zip(offsets, offsets[1:], strict=False)
                 if note.content[start:end].strip())


@dataclass(frozen=True, slots=True)
class NavigationSummary:
    text: str
    sources: tuple[SourceSpan, ...]

    def __post_init__(self) -> None:
        offsets = {(item.source_id, item.start, item.end) for item in self.sources}
        if (not self.text or not 1 <= len(self.sources) <= 5 or len(offsets) != len(self.sources)
                or len({(item.conversation, item.session) for item in self.sources}) != 1):
            raise ValueError("A summary needs one to five distinct source spans in one session")

    def valid_text(self, eligible: Mapping[str, MemoryNote]) -> str | None:
        return self.text if all(item.live(eligible) for item in self.sources) else None


@dataclass(frozen=True, slots=True)
class Expansion:
    navigation: str
    supplied: tuple[tuple[SourceSpan, str], ...]
    source_reads: int
    tokens: int
    elapsed_seconds: float
    capped: bool

    def text(self) -> str:
        return self.navigation + "".join(span.render(raw) for span, raw in self.supplied)


def expand_sources(summary: NavigationSummary, query: str, eligible: Mapping[str, MemoryNote],
                   count_tokens: Callable[[str], int], *, token_budget: int = 1024, seconds: float = 30) -> Expansion:
    """Supply up to two source spans from a live summary. No generator calls are made."""
    if not 1 <= token_budget <= 1024 or not 0 < seconds <= 30:
        raise ValueError("Expansion must use the frozen token and time bounds")
    started = time.monotonic()
    supplied: list[tuple[SourceSpan, str]] = []
    valid_summary = summary.valid_text(eligible)
    if valid_summary is None:
        elapsed = time.monotonic() - started
        return Expansion("", (), 0, 0, elapsed, elapsed >= seconds)
    navigation = f"[navigation] {valid_summary}\n"
    tokens = count_tokens(navigation)
    elapsed = time.monotonic() - started
    if type(tokens) is not int or not 0 <= tokens <= token_budget or elapsed >= seconds:
        return Expansion("", (), 0, 0, elapsed, True)
    reads = 0
    index = LexicalIndex({str(i): span.index_terms for i, span in enumerate(summary.sources)})
    ordered = [int(key) for key, _ in index.rank(query, 2)]
    if not ordered:
        ordered = list(range(min(2, len(summary.sources))))
    capped = False
    for position in ordered:
        if time.monotonic() - started >= seconds:
            capped = True
            break
        span = summary.sources[position]
        raw = span.resolve(eligible)
        reads += 1
        if raw is None:
            continue
        prompt = navigation + "".join(item.render(text) for item, text in supplied) + span.render(raw)
        total = count_tokens(prompt)
        if time.monotonic() - started >= seconds:
            capped = True
            break
        if type(total) is not int or not 0 <= total <= token_budget:
            capped = True
            continue
        supplied.append((span, raw))
        tokens = total
    return Expansion(navigation, tuple(supplied), reads, tokens, time.monotonic() - started, capped)
