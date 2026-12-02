"""One facade over memory content and its derived indexes."""

from __future__ import annotations

import builtins
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from memory.evolution.semantic_abstraction_engine import factual_content_eligible
from memory.graph.graph_builder import GraphBuilder
from memory.graph.graph_edge import GraphEdge
from memory.graph.graph_repository import ChromaGraphRepository, GraphRepository
from memory.memory_note import MemoryNote
from memory.memory_repository import ChromaMemoryRepository, InMemoryMemoryRepository, MemoryRepository
from memory.memory_types import MemoryType


def source_in_scope(context: dict[str, Any], scope: str | None) -> bool:
    if not scope:
        return True
    recorded = context.get("source_conversation_id") or context.get("conversation_id") or context.get("session_id")
    if recorded is not None or any(key in context for key in ("source_conversation_id", "conversation_id", "session_id")):
        return recorded == scope
    return context.get("source") != "verified_tool_execution"


@dataclass(slots=True)
class MemoryIndex(MemoryRepository):
    """Coordinate repository, graph, temporal, and metadata access.

    Memory content remains solely in ``repository``. The graph stores only
    derived node/edge metadata keyed by memory IDs.
    """

    repository: MemoryRepository
    graph_repository: GraphRepository | None = field(default_factory=GraphRepository)
    _graph_initialized: bool = field(default=False, init=False, repr=False)
    factual_only: bool = False
    source_conversation_id: str | None = None
    visible_ids: frozenset[str] | None = None
    observed_through: datetime | None = None

    def _visible(self, note: MemoryNote) -> bool:
        return self._eligible(note.id, note.context, note.content)

    def _eligible(self, note_id: str, context: dict[str, Any], content: str) -> bool:
        return (
            (self.visible_ids is None or note_id in self.visible_ids)
            and not context.get("superseded")
            and (not self.factual_only or factual_content_eligible(context, content))
            and source_in_scope(context, self.source_conversation_id)
        )

    def __post_init__(self) -> None:
        if self.graph_repository is None:
            self._graph_initialized = True

    @classmethod
    def for_repository(cls, repository: MemoryRepository) -> MemoryIndex:
        """Use a persistent graph mirror when the content repository is Chroma."""
        graph = (
            ChromaGraphRepository(str(repository.path), client=repository.client)
            if isinstance(repository, ChromaMemoryRepository)
            else GraphRepository()
        )
        return cls(repository, graph)

    def count(self) -> int:
        return self.repository.count()

    def clear(self) -> None:
        if self.factual_only or any(value is not None for value in (
            self.source_conversation_id, self.visible_ids, self.observed_through,
        )):
            raise ValueError("Clear requires the owning, unfiltered memory index.")
        with self.repository.transaction():
            if isinstance(self.repository, ChromaMemoryRepository):
                self.repository._require_writable()
            if self.graph_repository is not None:
                self.graph_repository.clear()
            self.repository.clear()
            self._graph_initialized = self.graph_repository is None

    def close(self) -> None:
        self.repository.close()

    def transaction(self):
        return self.repository.transaction()

    @property
    def capabilities(self) -> dict[str, bool]:
        """Return available index capabilities for route diagnostics."""
        return {
            "vector": True,
            "graph": self.graph_repository is not None,
            "temporal": True,
            "metadata": True,
        }

    def add(self, note: MemoryNote) -> MemoryNote:
        self._validate_procedure(note)
        with self.repository.transaction():
            saved = self.repository.add(note)
            self._index_note(saved)
            return saved

    def delete(self, note_id: str, memory_type: MemoryType) -> None:
        with self.repository.transaction():
            if self.repository.get(note_id, memory_type) is not None:
                # Withdraw summaries first so a partial delete cannot leave them eligible.
                for summary in self.repository.list(MemoryType.SEMANTIC):
                    if (
                        summary.context.get("source") == "memory_evolution"
                        and not summary.context.get("superseded")
                        and note_id in summary.lineage.parent_ids
                    ):
                        self.update(summary.with_updates(context={**summary.context, "superseded": True}))
            self.repository.delete(note_id, memory_type)
            if self.graph_repository and self.repository.get(note_id) is None:
                self.graph_repository.remove_node(f"node_{note_id}")

    def move(self, source: MemoryNote, target: MemoryNote) -> MemoryNote:
        self._validate_procedure(target)
        with self.repository.transaction():
            saved = self.repository.move(source, target)
            self._index_note(saved)
            return saved

    def update(self, note: MemoryNote) -> MemoryNote:
        self._validate_procedure(note)
        with self.repository.transaction():
            saved = self.repository.update(note)
            self._index_note(saved)
            return saved

    def get(self, note_id: str, memory_type: MemoryType | None = None) -> MemoryNote | None:
        note = self.repository.get(note_id, memory_type)
        return note if note is None or self._visible(note) else None

    def list(self, memory_type: MemoryType | None = None) -> builtins.list[MemoryNote]:
        return [note for note in self.repository.list(memory_type) if self._visible(note)]

    def query(
        self,
        embedding: Iterable[float],
        memory_type: MemoryType | None = None,
        limit: int = 10,
    ) -> builtins.list[tuple[MemoryNote, float]]:
        if isinstance(self.repository, InMemoryMemoryRepository):
            return self.repository.query(embedding, memory_type, limit, eligible=self._visible)
        if isinstance(self.repository, ChromaMemoryRepository) and self.repository.supports_filtered_query:
            return self.repository.query(embedding, memory_type, limit, eligible=self._eligible)
        excluded = sum(not self._visible(note) for note in self.repository.list(memory_type))
        rows = self.repository.query(embedding, memory_type, limit + excluded)
        return [(note, score) for note, score in rows if self._visible(note)][:limit]

    def _sync_graph(self) -> None:
        notes = self.repository.list()
        for note in notes:
            self._validate_procedure(note)
        if self.graph_repository is None:
            return
        ids = {note.id for note in notes}
        for node in tuple(self.graph_repository.nodes.values()):
            if node.memory_id not in ids:
                self.graph_repository.remove_node(node.id)
        for note in notes:
            self._index_note(note, reconcile=True)
        expected = {}
        for note in notes:
            if note.context.get("source") != "memory_evolution" or note.context.get("superseded"):
                continue
            for parent in note.lineage.parent_ids:
                if parent in ids:
                    edge = GraphEdge(
                        f"node_{parent}",
                        f"node_{note.id}",
                        "evolves_into",
                        metadata={"producer": "memory_evolution", "generation": note.lineage.generation},
                    )
                    expected[edge.key] = edge
        for edge in tuple(self.graph_repository.edges.values()):
            if edge.key[2:] == ("evolves_into", "memory_evolution") and edge.key not in expected:
                self.graph_repository.remove_edge(edge)
        for edge in expected.values():
            self.graph_repository.add_edge(edge)
        self._graph_initialized = True

    def ensure_graph_index(self) -> None:
        """Lazily synchronize pre-existing repository rows once before graph retrieval."""

        with self.repository.transaction():
            if not self._graph_initialized:
                self._sync_graph()

    def _index_note(self, note: MemoryNote, *, reconcile: bool = False) -> None:
        if self.graph_repository is None:
            return
        try:
            GraphBuilder(self.graph_repository).index_note(self.repository, note, reconcile=reconcile)
        except Exception:
            self._graph_initialized = False
            raise

    @staticmethod
    def _validate_procedure(note: MemoryNote) -> None:
        if note.memory_type is not MemoryType.PROCEDURAL:
            return
        if not (note.context.get("verified_success") is True or note.context.get("explicit_import") is True):
            raise ValueError("Procedural memory requires verified successful execution or explicit import provenance.")
