"""Retrieval controller that exposes structured APIs only."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

from memory.evolution.semantic_abstraction_engine import factual_evidence_eligible
from memory.memory_index import MemoryIndex, source_in_scope
from memory.memory_repository import MemoryRepository
from memory.memory_types import MemoryType
from memory.retrieval.dense_strategy import DenseRetrievalStrategy
from memory.retrieval.graph_strategy import GraphTraversalStrategy
from memory.retrieval.hybrid_fusion import HybridFusion, HybridFusionConfig
from memory.retrieval.query_analysis import ExpandedQuery, QueryAnalyzer, temporal_agreement
from memory.retrieval.reranker import Reranker
from memory.retrieval.retrieval_confidence import RetrievalConfidence, RetrievalConfidenceEstimator
from memory.retrieval.retrieval_request import RetrievalRequest, effective_time
from memory.retrieval.retrieval_result import RetrievalResult
from memory.retrieval.retrieval_strategy import RetrievalStrategy
from memory.retrieval.sparse_strategy import SparseRetrievalStrategy
from memory.retrieval.temporal_strategy import TemporalRetrievalStrategy
from monitoring.runtime_spans import record_retrieval
from monitoring.tracing import span

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z']+")
SEMANTIC_BOOST_WEIGHT = 0.08


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    results: tuple[RetrievalResult, ...]
    confidence: RetrievalConfidence
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RetrievalController:
    def __init__(
        self,
        repository: MemoryRepository,
        strategies: list[RetrievalStrategy] | None = None,
        fusion: HybridFusion | None = None,
        confidence_estimator: RetrievalConfidenceEstimator | None = None,
        reranker: Reranker | None = None,
        query_analyzer: QueryAnalyzer | None = None,
        memory_index: MemoryIndex | None = None,
        candidate_pool_multiplier: int = 6,
        candidate_pool_size: int = 30,
        strategy_names: tuple[str, ...] | None = None,
    ) -> None:
        self.memory_index = memory_index or (
            repository if isinstance(repository, MemoryIndex) else MemoryIndex(repository)
        )
        self.repository = self.memory_index
        self.strategies = strategies
        if strategy_names is not None and (not strategy_names or set(strategy_names) - {"dense", "sparse", "temporal", "graph"}):
            raise ValueError("Unsupported retrieval strategy selection")
        self.strategy_names = strategy_names
        self.fusion = fusion or HybridFusion(HybridFusionConfig.from_file())
        self.confidence_estimator = confidence_estimator or RetrievalConfidenceEstimator()
        self.reranker = reranker or Reranker()
        self.reranker.preflight()
        self.query_analyzer = query_analyzer or QueryAnalyzer()
        self.candidate_pool_multiplier = max(1, candidate_pool_multiplier)
        self.candidate_pool_size = max(1, candidate_pool_size)

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        with span("memory_retrieval") as observation:
            if observation.capture_enabled:
                observation.content(input={"query": request.query, "top_k": request.top_k,
                                           "profile": request.profile, "memory_types": request.memory_types,
                                           "state_filter": request.state_filter})
            result = self._retrieve(request)
            record_retrieval(observation, result)
            return result

    def _retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        request = self._prepare_request(request)
        if request.profile == "prima_full":
            self.memory_index.ensure_graph_index()
        candidate_top_k = max(request.top_k, self.candidate_pool_size, request.top_k * self.candidate_pool_multiplier)
        candidate_request = replace(request, top_k=candidate_top_k)
        active_strategies, skipped = self._strategies_for(request.profile)
        timings = {"embedding": 0.0, "sparse": 0.0, "dense": 0.0, "fusion": 0.0, "reranking": 0.0}
        if any(strategy.name == "dense" for strategy in active_strategies):
            started = perf_counter()
            candidate_request = replace(candidate_request, query_embedding=request.embedding())
            timings["embedding"] = (perf_counter() - started) * 1000
        by_strategy = {}
        scoped_index = replace(
            self.memory_index,
            factual_only=self.memory_index.factual_only or request.task_kind == "factual_qa",
            source_conversation_id=self.memory_index.source_conversation_id or request.session_id or None,
        )
        scoped_repository = request.as_of_view(scoped_index)
        for strategy in active_strategies:
            started = perf_counter()
            candidates = strategy.retrieve(candidate_request, scoped_repository)
            by_strategy[strategy.name] = [result for result in candidates
                if (request.task_kind != "factual_qa" or factual_evidence_eligible(result.note))
                and source_in_scope(result.note.context, request.session_id)]
            timings[strategy.name] = (perf_counter() - started) * 1000
        started = perf_counter()
        fused = self.fusion.fuse(by_strategy, top_k=candidate_request.top_k)
        if request.task_kind == "factual_qa":
            fused = [result for result in fused if factual_evidence_eligible(result.note)]
        fused = self._apply_state_filter(fused, request)
        fused = self._apply_semantic_boost(fused, request)
        timings["fusion"] = (perf_counter() - started) * 1000
        started = perf_counter()
        reranked_pool = self.reranker.rerank(fused, request)
        timings["reranking"] = (perf_counter() - started) * 1000
        reranked = reranked_pool[: request.top_k]
        confidence = self.confidence_estimator.estimate(reranked, request.top_k, request)
        diagnostics = self._diagnostics(
            request=request,
            by_strategy=by_strategy,
            fused=fused,
            reranked_pool=reranked_pool,
            final_results=reranked,
            confidence=confidence,
            skipped_strategies=skipped,
        )
        diagnostics["timings_ms"] = timings
        diagnostics["fusion_weights"] = dict(self.fusion.config.weights)
        return RetrievalResponse(results=tuple(reranked), confidence=confidence, diagnostics=diagnostics)

    def _prepare_request(self, request: RetrievalRequest) -> RetrievalRequest:
        rewrite = request.query_rewrite or self.query_analyzer.rewrite(request.query, request.affective_context)
        analysis = replace(request.analyzed_query or rewrite.analysis, reference_time=request.reference_time, historical=request.historical)
        rewrite = replace(rewrite, analysis=analysis)
        expanded = request.expanded_query or ExpandedQuery(
            text=rewrite.rewritten_query,
            terms=tuple(rewrite.provenance.get("expansion_terms", ())),
            expansion_map={
                str(key): tuple(str(item) for item in value)
                for key, value in dict(rewrite.provenance.get("expansion_map", {})).items()
            },
        )
        memory_types = request.memory_types
        if request.task_kind != "tool_request":
            memory_types = tuple(item for item in memory_types if item is not MemoryType.PROCEDURAL)
        return replace(
            request,
            analyzed_query=analysis,
            expanded_query=expanded,
            query_rewrite=rewrite,
            memory_types=memory_types,
        )

    def _strategies_for(self, profile: str) -> tuple[tuple[RetrievalStrategy, ...], dict[str, str]]:
        available: dict[str, RetrievalStrategy] = {
            "dense": DenseRetrievalStrategy(),
            "sparse": SparseRetrievalStrategy(),
            "temporal": TemporalRetrievalStrategy(),
        }
        if self.memory_index.graph_repository is not None:
            available["graph"] = GraphTraversalStrategy(self.memory_index.graph_repository)
        if self.strategies is not None:
            available = {strategy.name: strategy for strategy in self.strategies}
        selected = {
            "model_only": (),
            "simple_rag": ("dense", "sparse"),
            "prima_full": ("dense", "sparse", "temporal", "graph"),
        }.get(profile)
        if selected is None:
            raise ValueError(f"Unsupported retrieval profile: {profile!r}.")
        if self.strategy_names is not None:
            selected = tuple(name for name in selected if name in self.strategy_names)
        active = tuple(available[name] for name in selected if name in available)
        skipped = {
            name: (
                f"disabled by execution profile '{profile}'"
                if name not in selected
                else "capability unavailable"
            )
            for name in ("dense", "sparse", "temporal", "graph")
            if name not in {strategy.name for strategy in active}
        }
        return active, skipped

    def _apply_state_filter(self, results: list[RetrievalResult], request: RetrievalRequest) -> list[RetrievalResult]:
        if not request.state_filter:
            return results
        boosted: list[RetrievalResult] = []
        for result in results:
            snapshot = result.note.state_snapshot.to_dict()
            matches = 0
            checks = 0
            for section_name, expected_values in request.state_filter.items():
                if not isinstance(expected_values, dict):
                    continue
                section = snapshot.get(section_name, {})
                if not isinstance(section, dict):
                    continue
                for key, expected in expected_values.items():
                    checks += 1
                    if section.get(key) == expected:
                        matches += 1
            state_score = matches / checks if checks else 0.0
            if state_score:
                strategy_scores = dict(result.strategy_scores)
                strategy_scores["state"] = state_score
                boosted.append(result.with_score(min(1.0, result.score + state_score * 0.1), strategy_scores))
            else:
                boosted.append(result)
        return boosted

    def _apply_semantic_boost(self, results: list[RetrievalResult], request: RetrievalRequest) -> list[RetrievalResult]:
        analysis = request.analyzed_query
        if analysis is None:
            return results
        boosted: list[RetrievalResult] = []
        relation_terms = set(analysis.relations) | set(analysis.intents)
        intent_terms = set(analysis.preference_terms) | set(analysis.identity_attributes) | set(analysis.events)
        for result in results:
            text = result.note.content.lower()
            text_tokens = set(_tokens(text))
            entity_score = _entity_match(analysis.entities, analysis.aliases, text)
            relation_score = _term_match(relation_terms, text_tokens, text)
            intent_score = _term_match(intent_terms, text_tokens, text)
            temporal_score = temporal_agreement(analysis, effective_time(result.note))
            semantic_score = entity_score * 0.30 + relation_score * 0.25 + intent_score * 0.25 + temporal_score * 0.20
            strategy_scores = dict(result.strategy_scores)
            strategy_scores["semantic"] = round(semantic_score, 6)
            if analysis.temporal_constraints:
                strategy_scores["temporal_constraint"] = round(temporal_score, 6)
            explanation = dict(result.explanation)
            explanation["semantic_boost"] = {
                "entity": round(entity_score, 6),
                "relation": round(relation_score, 6),
                "intent": round(intent_score, 6),
                "temporal": round(temporal_score, 6),
                "weight": SEMANTIC_BOOST_WEIGHT,
            }
            boosted.append(replace(result, score=min(1.0, result.score + semantic_score * SEMANTIC_BOOST_WEIGHT), strategy_scores=strategy_scores, explanation=explanation))
        return sorted(boosted, key=lambda item: item.score, reverse=True)

    def _diagnostics(
        self,
        request: RetrievalRequest,
        by_strategy: dict[str, list[RetrievalResult]],
        fused: list[RetrievalResult],
        reranked_pool: list[RetrievalResult],
        final_results: list[RetrievalResult],
        confidence: RetrievalConfidence,
        skipped_strategies: dict[str, str],
    ) -> dict[str, Any]:
        analysis = request.analyzed_query
        expanded = request.expanded_query
        strategy_names = tuple(by_strategy)
        return {
            "question": request.query,
            "stage_limits": {"candidate_pool": max(request.top_k, self.candidate_pool_size, request.top_k * self.candidate_pool_multiplier), "returned": request.top_k},
            "expanded_query": expanded.to_dict() if expanded is not None else {"text": request.query, "terms": [], "expansion_map": {}},
            "query_rewrite": request.query_rewrite.to_dict() if request.query_rewrite is not None else {},
            "query_analysis": analysis.to_dict() if analysis is not None else {},
            "entities": list(analysis.entities) if analysis is not None else [],
            "relations": list(analysis.relations) if analysis is not None else [],
            "intents": list(analysis.intents) if analysis is not None else [],
            "events": list(analysis.events) if analysis is not None else [],
            "temporal_constraints": [constraint.to_dict() for constraint in analysis.temporal_constraints] if analysis is not None else [],
            "temporal_expressions": list(analysis.temporal_expressions) if analysis is not None else [],
            "preference_terms": list(analysis.preference_terms) if analysis is not None else [],
            "identity_attributes": list(analysis.identity_attributes) if analysis is not None else [],
            "expanded_query_terms": list(expanded.terms) if expanded is not None else [],
            "expansion_term_count": len(expanded.terms) if expanded is not None else 0,
            "dense_top30": self._serialize_results(by_strategy.get("dense", ())[:30]),
            "sparse_top30": self._serialize_results(by_strategy.get("sparse", ())[:30]),
            "fused_top30": self._serialize_results(fused[:30]),
            "reranked_top30": self._serialize_results(reranked_pool[:30]),
            "dense_candidates": self._serialize_results(by_strategy.get("dense", ())),
            "sparse_candidates": self._serialize_results(by_strategy.get("sparse", ())),
            "hybrid_candidates": self._serialize_results(fused),
            "reranked_candidates": self._serialize_results(reranked_pool),
            "final_candidates": self._serialize_results(final_results),
            "retrieval_confidence": confidence.to_dict(),
            "profile": request.profile,
            "task_kind": request.task_kind,
            "executed_strategies": list(strategy_names),
            "skipped_strategies": dict(skipped_strategies),
            "graph_reasoning_invoked": "graph" in strategy_names,
            "memory_index": dict(self.memory_index.capabilities),
            "reranker": self.reranker.diagnostics(),
        }

    def _serialize_results(self, results: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": result.note.id,
                "score": round(float(result.score), 6),
                "strategy_scores": {key: round(float(value), 6) for key, value in result.strategy_scores.items()},
                "timestamp": result.note.timestamp.isoformat(),
                "text": result.note.content,
                "source_session_id": result.note.context.get("source_session_id"),
                "source_turn_id": result.note.context.get("source_turn_id"),
                "explanation": dict(result.explanation),
            }
            for result in results
        ]


def _tokens(text: str) -> list[str]:
    return [token.lower().strip("'") for token in TOKEN_RE.findall(text) if len(token) > 2]


def _entity_match(entities: tuple[str, ...], aliases: dict[str, tuple[str, ...]], text: str) -> float:
    if not entities:
        return 0.5
    matches = 0
    for entity in entities:
        names = (entity, *aliases.get(entity, ()))
        if any(name.lower() in text for name in names):
            matches += 1
    return matches / max(1, len(entities))


def _term_match(terms: set[str], text_tokens: set[str], text: str) -> float:
    clean_terms = {term for term in terms if term}
    if not clean_terms:
        return 0.5
    matches = sum(1 for term in clean_terms if term in text_tokens or term in text)
    return matches / max(1, len(clean_terms))
