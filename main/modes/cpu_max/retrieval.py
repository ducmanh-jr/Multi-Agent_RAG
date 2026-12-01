"""
CPU Max Mode - Agentic Retrieval Agent (L3).
Maximal local performance on Lenovo ThinkBook 14 G8+ AHP (AMD Ryzen 7 H 255 + Radeon 780M):
  - Multi-document scoped indexing across all user-selected PDFs (state["pdf_paths"]).
  - Stanford STORM Multi-Perspective Query Decomposition + Supervisor DAG sub_queries.
  - Hybrid FTS5 + BM25 + Entity Coverage Reranking with Reciprocal Rank Fusion (RRF).
  - Distributed Page-Sampling for full-document & multi-document summary queries.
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
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf


class CPUMaxRetrievalAgent(BaseAgent):
    """Retrieval Agent for CPU Max: Full STORM expansion + Multi-Doc Scoped Hybrid RRF + Entity Rerank."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="CPUMaxRetrievalAgent", max_internal_retry=max_internal_retry)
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
            self.logger.warning(f"[CPU Max Retrieval] Corpus load failed: {e}")
            self.corpus_docs = []

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        clean_q = (query or "").strip()
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        evidence_gaps = state.get("evidence_gaps", [])
        seen_chunks = state.get("seen_chunks", []) or []
        plan_subs = state.get("sub_queries") or []
        required_entities = state.get("required_entities") or []
        top_k = int(state.get("top_k") or 8)

        if not plan_subs:
            plan = supervisor_planner.plan_query(clean_q, evidence_gaps, retry_count)
            plan_subs = plan.sub_queries
            required_entities = plan.required_entities
            top_k = plan.top_k

        # Detect summary / overview / comparison intent (avoid generic substrings like 'chính' which match 'độ chính xác')
        is_summary_query = any(
            w in clean_q.lower()
            for w in [
                "tóm tắt", "tổng quan", "nội dung chính", "ý chính", "điểm chính", "summary", "overview",
                "abstract", "giới thiệu", "đóng góp chính", "2 bài báo",
                "các bài báo", "nói về gì", "nói về cái gì", "/tom-tat", "tom-tat",
                "so sánh", "đối chiếu", "so sanh", "doi chieu", "khác nhau", "khác biệt", "so-sanh", "so_sanh", "compare", "/so-sanh"
            ]
        ) or bool(state.get("is_comparative_query") or state.get("intent") == "compare")

        self.logger.info(
            f"[CPU Max Retrieval] Running STORM + Hybrid RRF for: '{clean_q[:65]}' "
            f"(Retry={retry_count}, PDFs={len(pdf_paths)}, IsSummary={is_summary_query})"
        )

        # 1. Scope strictly to all user-selected PDFs via shared Searcher Builder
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
        if searcher_res["pdf_status"] == "NO_SELECTION":
            active_pool = self.corpus_docs
        else:
            active_pool = searcher_res["pdf_chunks"]

        # 2. Retrieval Strategy:
        # If this is a general summary/overview query: sample chunks distributed across representative pages!
        perspectives = []
        if is_summary_query and active_pool:
            docs_by_id: dict[str, dict[int, list[dict[str, Any]]]] = {}
            for chunk in active_pool:
                d_id = str(chunk.get("doc_id", "doc"))
                p_no = int(chunk.get("page_no", 1))
                docs_by_id.setdefault(d_id, {}).setdefault(p_no, []).append(chunk)

            sampled_summary: list[dict[str, Any]] = []
            for d_id, page_dict in docs_by_id.items():
                sorted_pages = sorted(page_dict.keys())
                max_page = sorted_pages[-1] if sorted_pages else 1

                # If large document (e.g. textbook > 20 pages), skip frontmatter (pages 1-15) to avoid cover, copyright & editor lists
                if max_page > 20:
                    body_pages = [p for p in sorted_pages if p >= 16]
                    pages_to_sample = body_pages if len(body_pages) >= 5 else sorted_pages
                else:
                    pages_to_sample = sorted_pages

                # Evenly sample 16-20 representative pages across the document body
                sample_count = min(len(pages_to_sample), 20)
                if sample_count > 0:
                    step = len(pages_to_sample) / float(sample_count)
                    chosen_pages = [pages_to_sample[int(i * step)] for i in range(sample_count)]
                    for p in chosen_pages:
                        chunks_on_page = page_dict[p]
                        best_chunk = max(chunks_on_page, key=lambda c: len(str(c.get("text", "")).strip()))
                        sampled_summary.append(best_chunk)

            fused = sampled_summary if sampled_summary else active_pool[: max(top_k, 20)]
            combined_queries = [clean_q]
        else:
            # Multi-perspective STORM expansion (bypassed if Ollama local server is offline)
            from utils.llm_client import probe_ollama_models
            ollama_stat = probe_ollama_models(timeout=1.5)
            if ollama_stat.get("online"):
                perspectives, storm_subs = generate_research_perspectives(clean_q)
            else:
                perspectives, storm_subs = [], []
            combined_queries = []
            for q_cand in [clean_q] + list(plan_subs) + list(storm_subs):
                if q_cand and q_cand not in combined_queries:
                    combined_queries.append(q_cand)
            combined_queries = combined_queries[:5]

            # Multi-query FTS5 + BM25 search via shared Lexical RRF engine
            fused = execute_lexical_rrf_search(
                active_fts,
                active_bm25,
                combined_queries,
                top_k=top_k,
                rrf_top_n=top_k + 3,
                rrf_k=60,
                max_queries=5,
                empty_fallback_pool=active_pool if is_summary_query else None,
                empty_fallback_limit=top_k,
            )

        # 3. Cross-Encoder style Entity & Numeric Reranking on fused candidates
        if fused and required_entities and not is_summary_query:
            fused = apply_entity_priority_boost(
                fused,
                required_entities,
                weight=0.35,
                limit=top_k,
            )
        else:
            fused = fused[: max(top_k, 8)]

        dedup_res = apply_seen_chunks_dedup(
            seen_chunks,
            fused,
            top_k=top_k,
            retry_count=retry_count,
            output_limit=max(top_k, 8) if (is_summary_query or not required_entities) else top_k,
        )
        fresh_docs = dedup_res["retrieved_docs"]
        no_new_evidence = dedup_res["no_new_evidence"]
        all_seen = dedup_res["seen_chunks"]

        trace = self.log_action(
            "cpu_max_retrieval_completed",
            {
                "engine": "STORM_Hybrid_RRF_EntityRerank",
                "scoped_to_selected_pdfs": len(pdf_paths),
                "is_summary_query": is_summary_query,
                "queries_executed": len(combined_queries),
                "retrieved_count": len(fresh_docs),
                "perspectives_count": len(perspectives),
            },
        )

        return {
            "perspectives": perspectives,
            "sub_queries": combined_queries,
            "required_entities": required_entities,
            "retrieved_docs": fresh_docs,
            "seen_chunks": all_seen,
            "no_new_evidence": no_new_evidence,
            "reasoning_trace": [trace],
        }
