"""
GPU Max Mode - Agentic Retrieval Agent (L3-L4 32B Reasoning on Dual T4).
Features:
  - Uses fast /no_think mode on Qwen3-32B-AWQ for sub-query planning (avoids CoT latency during routing).
  - Strictly scopes to user-selected PDF (state["pdf_path"]) via load_or_parse_selected_pdf().
  - Multi-query Hybrid FTS5 + BM25 + RRF with Entity & Numeric priority reranking.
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
from core.base_agent import BaseAgent
from core.schemas import RouterPlanOutput
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client


class GPUMaxRetrievalAgent(BaseAgent):
    """Retrieval Agent for GPU Max: 32B /no_think planner + Document-Scoped Hybrid RRF."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUMaxRetrievalAgent", max_internal_retry=max_internal_retry)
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
            self.logger.warning(f"[GPU Max Retrieval] Corpus load failed: {e}")
            self.corpus_docs = []

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []

        local_plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
        sub_queries = list(state.get("sub_queries") or local_plan.sub_queries)
        required_entities = list(state.get("required_entities") or local_plan.required_entities)
        top_k = int(state.get("top_k") or 8)

        self.logger.info(f"[GPU Max Retrieval] 32B /no_think routing + Hybrid search for: '{query[:65]}'")

        # Fast /no_think 32B query decomposition on first pass if complex
        if self.settings.REMOTE_INFERENCE_URL and retry_count == 0 and local_plan.complexity == "HIGH":
            try:
                res_32b = llm_client.call_gpu_max_32b(
                    prompt=(
                        f"Phân tách câu hỏi nghiên cứu sau thành tối đa 3 câu truy vấn tìm kiếm con (sub_queries) "
                        f"ngắn gọn, chính xác: \"{query}\".\n"
                        f'Chỉ trả về JSON: {{"sub_queries": ["...", "..."], "top_k": 8}}'
                    ),
                    enable_thinking=False,  # Fast /no_think mode for tool routing!
                    temperature=0.1,
                    max_tokens=256,
                    json_mode=True,
                )
                parsed_plan = RouterPlanOutput.from_dict(res_32b.get("parsed", {}), default_query=query)
                if parsed_plan.sub_queries:
                    sub_queries = list(dict.fromkeys(parsed_plan.sub_queries + sub_queries))[:4]
            except Exception as exc:
                self.logger.info(f"[GPU Max Retrieval] Using local Supervisor sub_queries ({exc})")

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

        is_summary_query = any(
            w in query.lower()
            for w in [
                "tóm tắt", "tổng quan", "nội dung chính", "chính", "summary", "overview",
                "abstract", "giới thiệu", "phương pháp", "kết quả", "đóng góp", "2 bài báo",
                "các bài báo", "nói về gì", "nói về cái gì", "/tom-tat", "tom-tat",
                "so sánh", "đối chiếu", "so sanh", "doi chieu", "khác nhau", "khác biệt", "so-sanh", "so_sanh", "compare", "/so-sanh"
            ]
        ) or bool(state.get("is_comparative_query") or state.get("intent") == "compare")

        # 2. Multi-query hybrid search via shared Lexical RRF engine
        fused = execute_lexical_rrf_search(
            active_fts,
            active_bm25,
            sub_queries,
            top_k=top_k,
            rrf_top_n=top_k + 2,
            rrf_k=60,
            max_queries=4,
            empty_fallback_pool=active_pool if is_summary_query else None,
            empty_fallback_limit=top_k,
        )

        # 3. Entity priority boost (weight=0.35)
        fused = apply_entity_priority_boost(
            fused,
            required_entities,
            weight=0.35,
            limit=top_k,
        )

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
            "gpu_max_retrieval_completed",
            {
                "gpu": "Dual_T4_32GB_TP2",
                "model": "Qwen3-32B-AWQ (/no_think router)",
                "scoped_to_selected_pdf": bool(pdf_chunks),
                "sub_queries": sub_queries,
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


