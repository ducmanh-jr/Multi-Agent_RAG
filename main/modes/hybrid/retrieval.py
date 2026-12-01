"""
Hybrid Mode - Adaptive Retrieval Agent (Policy-Compliant Cascade).
Hierarchical Autonomous Resilience via ModelGateway (ZERO Gemini):
  - Priority 1: GPU Finetune Router LoRA (01_agent1_router) on Kaggle GPU.
  - Priority 2 (100% Offline): Local Supervisor Planner + C-Engine FTS5 + BM25 search.
"""

from __future__ import annotations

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
from agents.agent1_retrieval.tools.perspective import generate_research_perspectives
from core.base_agent import BaseAgent
from core.model_gateway import model_gateway
from core.schemas import RouterPlanOutput
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client
from utils.local_vulkan_setup import probe_all_capabilities


class HybridRetrievalAgent(BaseAgent):
    """Hybrid Retrieval: GPU Finetune Router LoRA -> Local FTS5/BM25 (Zero Gemini)."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="HybridRetrievalAgent", max_internal_retry=max_internal_retry)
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
            self.logger.warning(f"[Hybrid Retrieval] Corpus load failed: {e}")
            self.corpus_docs = []

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []

        # Default Tier 3 Plan: Local Supervisor
        plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
        sub_queries = list(state.get("sub_queries") or plan.sub_queries)
        required_entities = list(state.get("required_entities") or plan.required_entities)
        top_k = int(state.get("top_k") or plan.top_k)
        alpha = float(state.get("alpha") or getattr(plan, "alpha", 0.5) or 0.5)
        planning_backend = "local_supervisor"

        caps = probe_all_capabilities()
        backend_chain = model_gateway.get_hybrid_backend_chain(caps, stage="retrieval")

        # =====================================================================
        # Priority 1: GPU Finetune Router LoRA (if online); Local CPU otherwise
        # (Gemini is strictly forbidden in Hybrid mode per ModelGateway policy)
        # =====================================================================
        if "gpu_finetune" in backend_chain and retry_count == 0:
            try:
                router_res = llm_client.call_kaggle_specialist(
                    endpoint="api/router",
                    payload={"query": query, "adapter": "router"},
                    adapter="router",
                )
                lora_plan = RouterPlanOutput.from_dict(router_res, default_query=query)
                for lsq in lora_plan.sub_queries[:2]:
                    if lsq not in sub_queries:
                        sub_queries.append(lsq)
                alpha = lora_plan.alpha
                planning_backend = "gpu_finetune_router_lora"
            except Exception as e:
                self.logger.warning(f"[Hybrid Retrieval] GPU Finetune Router failed ({e}), using local supervisor.")

        # Generate STORM research perspectives to augment queries
        perspectives, storm_subs = generate_research_perspectives(query)
        for sq in storm_subs[:2]:
            if sq not in sub_queries:
                sub_queries.append(sq)
        sub_queries = sub_queries[:5]

        # =====================================================================
        # Scope strictly to user-selected PDF(s) via shared Searcher Builder
        # =====================================================================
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

        # Multi-query FTS5 + BM25 search with weighted RRF via shared Lexical RRF engine
        lexical_weight = max(0.1, 1.0 - alpha)
        fused = execute_lexical_rrf_search(
            active_fts,
            active_bm25,
            sub_queries,
            top_k=top_k,
            rrf_top_n=top_k + 4,
            rrf_k=60,
            list_weight=lexical_weight,
            max_queries=5,
            empty_fallback_pool=active_pool,
            empty_fallback_limit=top_k,
        )

        # Priority reranking via required entities (weight=0.40)
        fused = apply_entity_priority_boost(
            fused,
            required_entities,
            weight=0.40,
            limit=top_k,
        )

        dedup_res = apply_seen_chunks_dedup(
            seen_chunks,
            fused,
            top_k=top_k,
            retry_count=retry_count,
            merge_seen_into_output=True,
            output_limit=top_k + 4,
        )
        merged_docs = dedup_res["retrieved_docs"]
        fresh_docs = dedup_res["fresh_docs"]
        no_new_evidence = dedup_res["no_new_evidence"]
        all_seen = dedup_res["seen_chunks"]

        trace = self.log_action(
            f"Truy hồi FTS5 + BM25 ({planning_backend}) kết nối {len(merged_docs)} đoạn trích",
            {
                "planning_backend": planning_backend,
                "scoped_to_selected_pdf": bool(pdf_chunks),
                "sub_queries": sub_queries,
                "retrieved_count": len(merged_docs),
                "fresh_count": len(fresh_docs),
            },
        )

        return {
            "perspectives": perspectives,
            "sub_queries": sub_queries,
            "required_entities": required_entities,
            "retrieved_docs": merged_docs[: top_k + 4],
            "seen_chunks": all_seen,
            "no_new_evidence": no_new_evidence,
            "reasoning_trace": [trace],
        }
