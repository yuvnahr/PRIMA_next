"""Bounded structural ablation on an eligible reconciled graph snapshot."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import networkx as nx

from memory.graph.graph_repository import GraphRepository


@dataclass(frozen=True, slots=True)
class StructuralRanks:
    graph_off: tuple[str, ...]
    degree: tuple[str, ...]
    pagerank: tuple[str, ...]
    visits: int
    nodes: int
    edges: int
    capped: bool
    converged: bool


class StructuralRanking:
    """Rerank an unchanged pool. Rebuild after graph reconciliation or scope changes."""

    def __init__(self, graph: GraphRepository, eligible_ids: Collection[str]) -> None:
        self._eligible = frozenset(eligible_ids)
        nodes = {key: node.memory_id for key, node in graph.nodes.items() if node.memory_id in self._eligible}
        strongest: dict[str, dict[str, float]] = defaultdict(dict)
        for edge in graph.edges.values():
            left, right = nodes.get(edge.source_id), nodes.get(edge.target_id)
            if left is None or right is None or left == right:
                continue
            if not math.isfinite(edge.weight) or edge.weight <= 0:
                raise ValueError("Structural ranking requires finite positive link weights")
            weight = max(edge.weight, strongest[left].get(right, 0.0))
            strongest[left][right] = strongest[right][left] = weight
        self._neighbors = {key: sorted(rows.items(), key=lambda row: (-row[1], row[0]))
                           for key, rows in strongest.items()}

    def compare(self, pool: Sequence[str]) -> StructuralRanks:
        if len(pool) > 30 or len(pool) != len(set(pool)):
            raise ValueError("The matched candidate pool holds at most 30 distinct sources")
        off = tuple(source for source in pool if source in self._eligible)
        if not off:
            return StructuralRanks((), (), (), 0, 0, 0, False, True)
        seeds = off[:5]
        graph, visits, capped = self._frontier(seeds)
        degree = sorted(off, key=lambda key: -int(graph.degree[key]) if key in graph else 0)
        converged = True
        try:
            scores = nx.pagerank(graph, personalization=dict.fromkeys(seeds, 1.0), max_iter=20, tol=1e-4)
            pagerank = sorted(off, key=lambda key: -scores.get(key, 0.0))
        except nx.PowerIterationFailedConvergence:
            converged = False
            pagerank = list(off)
        return StructuralRanks(off, tuple(degree), tuple(pagerank), visits, graph.number_of_nodes(),
                               graph.number_of_edges(), capped, converged)

    def _frontier(self, seeds: tuple[str, ...]) -> tuple[nx.Graph, int, bool]:
        graph = nx.Graph()
        graph.add_nodes_from(seeds)
        pending = deque(seeds)
        visits = 0
        capped = False
        while pending:
            current = pending.popleft()
            for neighbor, weight in self._neighbors.get(current, ()):
                if visits == 300:
                    return graph, visits, True
                visits += 1
                if neighbor not in graph:
                    if graph.number_of_nodes() == 100:
                        capped = True
                        continue
                    pending.append(neighbor)
                graph.add_edge(current, neighbor, weight=weight)
        return graph, visits, capped
