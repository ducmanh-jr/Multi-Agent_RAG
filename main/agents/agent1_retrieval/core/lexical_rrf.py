"""Shared Lexical RRF & Entity Priority Boost engine for all execution modes."""

from __future__ import annotations

from typing import Any, Optional

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion


def execute_lexical_rrf_search(
    fts5_searcher: Optional[SQLiteFTS5Searcher],
    bm25_searcher: Optional[SimpleBM25],
    queries: list[str],
    *,
    top_k: int,
    rrf_top_n: Optional[int] = None,
    rrf_k: int = 60,
    list_weight: Optional[float] = None,
    max_queries: Optional[int] = None,
    empty_fallback_pool: Optional[list[dict[str, Any]]] = None,
    empty_fallback_limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Runs SQLite FTS5 + SimpleBM25 across `queries` and fuses candidate lists via RRF.
    Preserves mode-specific parameters (`rrf_top_n`, `rrf_k`, `list_weight`, `max_queries`,
    and `empty_fallback_pool`) without altering scoring or ranking semantics.
    """
    active_queries = [q for q in (queries or []) if isinstance(q, str) and q.strip()]
    if max_queries is not None:
        active_queries = active_queries[:max_queries]

    candidate_lists: list[list[dict[str, Any]]] = []
    list_weights: list[float] = []

    for q in active_queries:
        if fts5_searcher is not None:
            fts_res = fts5_searcher.search(q, top_k=top_k)
            if fts_res:
                candidate_lists.append(fts_res)
                if list_weight is not None:
                    list_weights.append(list_weight)
        if bm25_searcher is not None:
            bm25_res = bm25_searcher.search(q, top_k=top_k)
            if bm25_res:
                candidate_lists.append(bm25_res)
                if list_weight is not None:
                    list_weights.append(list_weight)

    fused = reciprocal_rank_fusion(
        candidate_lists,
        k=rrf_k,
        weights=list_weights if (list_weight is not None and list_weights) else None,
        top_n=rrf_top_n,
    )

    if not fused and empty_fallback_pool:
        cap = empty_fallback_limit if empty_fallback_limit is not None else top_k
        return list(empty_fallback_pool[: min(cap, len(empty_fallback_pool))])

    return fused


def apply_entity_priority_boost(
    fused_docs: list[dict[str, Any]],
    required_entities: list[str],
    *,
    weight: float = 0.35,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Applies mode-specific entity priority boost:
      score = (1.0 / (rank_idx + 1)) + weight * ent_hits
    Uses Python's stable sort to preserve RRF tie-break order.
    """
    if not fused_docs or not required_entities:
        return list(fused_docs[:limit]) if limit is not None else list(fused_docs)

    scored: list[tuple[float, dict[str, Any]]] = []
    for r_idx, doc in enumerate(fused_docs):
        txt_l = str(doc.get("text") or "").lower()
        ent_hits = sum(1 for ent in required_entities if ent and ent.lower() in txt_l)
        score = (1.0 / (r_idx + 1)) + weight * ent_hits
        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    ordered = [doc for _, doc in scored]
    return ordered[:limit] if limit is not None else ordered
