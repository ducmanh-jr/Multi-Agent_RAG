"""
Gemini Mode - Agentic Retrieval Agent (L3-L4, Quota-Optimized).
Features:
  - Strictly scopes to user-selected PDF (state["pdf_path"]) via load_or_parse_selected_pdf().
  - Combines Supervisor DAG sub_queries + STORM perspectives.
  - Hybrid FTS5 + BM25 + Entity/Numeric Reranking (0 unnecessary API calls during local indexing).
"""

from __future__ import annotations

import os
from typing import Any

from agents.agent1_retrieval.core.corpus import load_corpus_into_searchers
from agents.agent1_retrieval.core.lexical_rrf import (
    apply_entity_priority_boost,
    execute_lexical_rrf_search,
)
from agents.agent1_retrieval.core.searchers import build_active_searchers
from agents.agent1_retrieval.core.seen_chunks import apply_seen_chunks_dedup
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from core.base_agent import BaseAgent
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf


class GeminiRetrievalAgent(BaseAgent):
    """Agentic Retrieval for Gemini Mode: Document-scoped multi-query RRF + Entity Rerank."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GeminiRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        self._load_corpus()

    def _load_corpus(self):
        try:
            count = load_corpus_into_searchers(
                self.settings.CORPUS_PATH,
                self.fts5_searcher,
                self.bm25_fallback,
            )
            self.corpus_docs = list(self.bm25_fallback.docs) if count else []
        except Exception as e:
            self.logger.warning(f"[Gemini Retrieval] Error loading corpus: {e}")
            self.corpus_docs = []

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        pdf_path = state.get("pdf_path")
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []
        sub_queries = state.get("sub_queries") or []
        required_entities = state.get("required_entities") or []
        top_k = int(state.get("top_k") or 7)

        if not sub_queries:
            plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
            sub_queries = plan.sub_queries
            required_entities = plan.required_entities
            top_k = plan.top_k

        self.logger.info(
            f"[Gemini Retrieval] Query='{query[:65]}' | SubQueries={len(sub_queries)} | "
            f"PDF={os.path.basename(pdf_path) if pdf_path else 'Corpus'}"
        )

        # 1. Scope strictly to user-selected PDF(s) via shared Searcher Builder
        searcher_res = build_active_searchers(
            pdf_path=pdf_path,
            pdf_paths=state.get("pdf_paths"),
            default_fts5=self.fts5_searcher,
            default_bm25=self.bm25_fallback,
            pdf_loader=load_or_parse_selected_pdf,
            index_cache=None,
        )
        active_fts = searcher_res["fts5"]
        active_bm25 = searcher_res["bm25"]
        pdf_chunks = searcher_res["pdf_chunks"]
        active_pool = (
            self.corpus_docs
            if searcher_res["pdf_status"] == "NO_SELECTION"
            else pdf_chunks
        )

        # 2. Multi-query hybrid search over FTS5 + BM25 via shared Lexical RRF engine
        fused = execute_lexical_rrf_search(
            active_fts,
            active_bm25,
            sub_queries,
            top_k=top_k,
            rrf_top_n=top_k + 2,
            rrf_k=60,
            max_queries=4,
            empty_fallback_pool=active_pool,
            empty_fallback_limit=top_k,
        )

        # 3. Entity & Numeric priority boost (weight=0.35)
        fused = apply_entity_priority_boost(
            fused,
            required_entities,
            weight=0.35,
            limit=top_k,
        )

        # 4. Deduplicate against seen_chunks via shared seen_chunks engine
        dedup_res = apply_seen_chunks_dedup(
            seen_chunks,
            fused,
            top_k=top_k,
            retry_count=retry_count,
            output_limit=top_k,
        )
        fresh_docs = dedup_res["retrieved_docs"]
        no_new_evidence = dedup_res["no_new_evidence"]
        all_seen = dedup_res["seen_chunks"]

        trace = self.log_action(
            "gemini_retrieval_completed",
            {
                "scoped_to_selected_pdf": bool(pdf_chunks),
                "sub_queries_count": len(sub_queries),
                "retrieved_count": len(fresh_docs),
            },
        )

        return {
            "sub_queries": sub_queries,
            "required_entities": required_entities,
            "retrieved_docs": fresh_docs,
            "seen_chunks": all_seen,
            "no_new_evidence": no_new_evidence,
            "reasoning_trace": [trace],
        }
