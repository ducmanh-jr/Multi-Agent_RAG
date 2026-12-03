"""
GPU Finetune Mode - Agentic Retrieval Agent (7-Model SOTA Pipeline).
Leverages Remote GPU Worker powered by:
  1. Fine-tuned 'router' (01_agent1_router) QLoRA on Qwen2.5-7B:
     - Predicts query intent, multi-angle sub-queries, dynamic alpha (dense/sparse weight), top_k.
  2. Fine-tuned 'bge_m3_lora' (06_embedding_bge_m3) for high-density semantic embedding.
  3. Fine-tuned 'reranker_bge_large' (07_reranker_bge_large) CoREB LoRA for cross-encoder reranking.
  4. Scopes strictly to user-selected PDF via load_or_parse_selected_pdf().
"""

from __future__ import annotations

import os
import re
from typing import Any

from agents.agent1_retrieval.core import (
    apply_seen_chunks_dedup,
    build_active_searchers,
    execute_lexical_rrf_search,
    load_corpus_into_searchers,
)
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from core.base_agent import BaseAgent
from core.schemas import RouterPlanOutput
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client


ROUTER_TRAINING_SYSTEM_PROMPT = (
    "You are an intelligent routing agent for an Academic RAG system. "
    "Analyze the user query and output a JSON object with: intent, sub_queries, alpha (0.0 to 1.0), top_k (1 to 15), and reasoning."
)


class GPUFinetuneRetrievalAgent(BaseAgent):
    """Retrieval Agent powered by Fine-Tuned Router + BGE-M3 + BGE-Reranker-Large."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUFinetuneRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        self._pdf_index_cache: dict[str, dict[str, Any]] = {}
        self._load_corpus()

    def _load_corpus(self):
        try:
            load_corpus_into_searchers(
                self.settings.CORPUS_PATH,
                self.fts5_searcher,
                self.bm25_fallback,
            )
            self.corpus_docs = list(getattr(self.bm25_fallback, "documents", []) or [])
        except Exception as e:
            self.logger.warning(f"[GPU Finetune Retrieval] Corpus load failed: {e}")
            self.corpus_docs = []

    def run(self, state: AgentState) -> dict[str, Any]:
        from agents.agent1_retrieval.core.searchers import resolve_pdf_paths
        from core.state import normalize_seen_chunks, merge_seen_chunks

        query = state.get("query", "")
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths")
        retry_count = state.get("retry_count", 0)
        seen_chunks = normalize_seen_chunks(state.get("seen_chunks"))

        # 1. Start with local Supervisor plan, enrich with fine-tuned Router QLoRA
        local_plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
        sub_queries = list(state.get("sub_queries") or local_plan.sub_queries)
        required_entities = list(state.get("required_entities") or local_plan.required_entities)
        alpha = float(state.get("alpha") or local_plan.alpha)
        top_k = int(state.get("top_k") or local_plan.top_k)
        if state.get("document_id") or state.get("document_ids"):
            top_k = max(top_k, 10)
        intent = local_plan.intent

        self.logger.info(f"[GPU Finetune Retrieval] Invoking Fine-Tuned Router for query: '{query[:65]}'")

        if self.settings.REMOTE_INFERENCE_URL and retry_count == 0 and not sub_queries:
            try:
                router_res = llm_client.call_kaggle_specialist(
                    endpoint="api/router",
                    payload={"query": query, "adapter": "router"},
                    fallback_prompt=query,
                    fallback_system="",
                    adapter="router",
                    timeout=20.0,
                )
                lora_plan = RouterPlanOutput.from_dict(router_res, default_query=query)
                if lora_plan.sub_queries:
                    merged_subs = list(dict.fromkeys(lora_plan.sub_queries + sub_queries))[:4]
                    sub_queries = merged_subs
                alpha = lora_plan.alpha
                top_k = lora_plan.top_k
                intent = lora_plan.intent
                self.logger.info(f"[GPU Finetune Retrieval] Router fine-tuned plan: intent={intent}, sub_queries={len(sub_queries)}, alpha={alpha:.2f}")
            except Exception as e:
                self.logger.warning(f"[GPU Finetune Retrieval] Remote router fallback to Supervisor ({e})")

        # 2. Scope strictly to user-selected PDF(s) if provided (supports both pdf_path & pdf_paths)
        searcher_state = build_active_searchers(
            pdf_path=pdf_path,
            pdf_paths=pdf_paths,
            default_fts5=self.fts5_searcher,
            default_bm25=self.bm25_fallback,
            pdf_loader=load_or_parse_selected_pdf,
            index_cache=self._pdf_index_cache,
        )
        pdf_chunks = searcher_state["pdf_chunks"]
        active_fts = searcher_state["fts5"]
        active_bm25 = searcher_state["bm25"]
        if not pdf_chunks and searcher_state["missing_paths"]:
            for p in searcher_state["missing_paths"]:
                pdf_chunks.extend(load_or_parse_selected_pdf(p) or [])
            if pdf_chunks:
                active_fts = SQLiteFTS5Searcher()
                active_bm25 = SimpleBM25()
                active_fts.fit(pdf_chunks)
                active_bm25.fit(pdf_chunks)
        if pdf_chunks:
            # 2.1 Explicit Target Page Routing & Out-of-Bounds Detection:
            page_match = re.search(r"\b(?:trang|page)\s*(\d+)\b", query, re.IGNORECASE)
            if page_match:
                req_page = int(page_match.group(1))
                all_pages = [int(c.get("page_no") or 1) for c in pdf_chunks]
                max_doc_page = max(all_pages) if all_pages else 1
                min_doc_page = min(all_pages) if all_pages else 1
                doc_name = os.path.basename(pdf_path) if pdf_path else "tài liệu mục tiêu"

                if req_page > max_doc_page or req_page < min_doc_page:
                    out_of_bounds_msg = (
                        f"Tài liệu mục tiêu ({doc_name}) chỉ có {max_doc_page} trang (từ trang {min_doc_page} đến trang {max_doc_page}). "
                        f"Không tồn tại trang {req_page}. Vui lòng chọn số trang hợp lệ trong phạm vi tài liệu."
                    )
                    self.logger.warning(f"[GPU Finetune Retrieval] Out-of-bounds page requested: {req_page} > {max_doc_page}")
                    trace = self.log_action("gpu_finetune_retrieval_page_out_of_bounds", {"req_page": req_page, "max_page": max_doc_page})
                    return {
                        "retrieved_docs": [],
                        "source_units": [],
                        "evidence_status": "NOT_FOUND",
                        "answer_status": "NOT_FOUND_IN_DOCUMENT",
                        "answer": out_of_bounds_msg,
                        "final_report": (
                            f"# Báo cáo Thẩm định Học thuật (Academic Audit Report)\n\n"
                            f"> **Trạng thái Thẩm định:** [`OUT_OF_BOUNDS_PAGE` | `HONEST_REFUSAL`]\n\n"
                            f"### 1. Tóm tắt Kết luận\n"
                            f"{out_of_bounds_msg}\n\n"
                            f"### 2. Chi tiết Thẩm định\n"
                            f"- **Yêu cầu đối chiếu:** *\"{query}\"*\n"
                            f"- **Kết luận xác minh:** Số trang yêu cầu ({req_page}) nằm ngoài phạm vi số trang thực tế của tài liệu mục tiêu ({min_doc_page}..{max_doc_page}). "
                            f"Hệ thống từ chối tạo sinh nội dung suy đoán để tuân thủ nghiêm ngặt chính sách bảo vệ trung thực học thuật (Zero-Hallucination Policy).\n"
                        ),
                        "sub_queries": sub_queries,
                        "required_entities": required_entities,
                        "alpha": alpha,
                        "top_k": top_k,
                        "seen_chunks": seen_chunks,
                        "no_new_evidence": True,
                        "citations": [],
                        "reasoning_trace": [trace],
                    }

        active_pool = pdf_chunks if pdf_chunks else self.corpus_docs

        # 3-4. Multi-query hybrid search over FTS5 + BM25 + RRF
        fused_docs = execute_lexical_rrf_search(
            active_fts,
            active_bm25,
            sub_queries,
            top_k=top_k,
            rrf_top_n=None,
            rrf_k=60,
            max_queries=4,
            empty_fallback_pool=active_pool,
            empty_fallback_limit=top_k,
        )

        # 4.1 Explicit Target Page Boost:
        # If the query targets a specific valid page (e.g. trang 12), ensure that page's chunks are at position #1!
        page_match = re.search(r"\b(?:trang|page)\s*(\d+)\b", query, re.IGNORECASE)
        if page_match and pdf_chunks:
            req_page = int(page_match.group(1))
            target_page_chunks = [c for c in pdf_chunks if int(c.get("page_no") or 0) == req_page]
            if target_page_chunks:
                self.logger.info(f"[GPU Finetune Retrieval] Prioritizing {len(target_page_chunks)} chunks from target page {req_page}")
                other_fused = [d for d in fused_docs if int(d.get("page_no") or 0) != req_page]
                fused_docs = target_page_chunks + other_fused
                top_k = max(top_k, len(target_page_chunks) + 3)

        # 4.2 Explicit Table/Section Marker Boost:
        # If the query specifically targets a table or section (e.g. Table 1, Table 2, Table 3, Bảng 1, Bảng 2, Bảng 3),
        # prioritize chunks containing that exact marker to the front.
        target_markers = re.findall(r"\b(?:table|bảng)\s*\d+\b", query, re.IGNORECASE)
        if target_markers and fused_docs:
            def _marker_score(doc: dict[str, Any]) -> int:
                text = str(doc.get("text") or "").lower()
                return sum(1 for m in target_markers if m.lower() in text)
            fused_docs = sorted(fused_docs, key=_marker_score, reverse=True)

        # 4.3 General Document Summary / Overview / Metadata Query Boost:
        # Ensure introductory context (page 1, page 2) is present for summary or author/year/title queries.
        is_head_query = any(
            k in query.lower()
            for k in (
                "tóm tắt", "tổng quan", "summary", "overview", "/tom-tat",
                "tác giả", "năm xuất bản", "xuất bản", "author", "published", "year", "tổ chức", "affiliation", "tiêu đề", "title",
            )
        )
        if is_head_query and pdf_chunks:
            head_chunks = [c for c in pdf_chunks if int(c.get("page_no") or 1) in (1, 2)][:2]
            existing_ids = {d.get("id") for d in fused_docs}
            for hc in reversed(head_chunks):
                if hc.get("id") not in existing_ids:
                    fused_docs.insert(0, hc)
                    existing_ids.add(hc.get("id"))

        # 5. Remote Reranker enhancement via 07_reranker_bge_large LoRA if available
        if self.settings.REMOTE_INFERENCE_URL and fused_docs:
            try:
                candidate_texts = [d.get("text", "")[:500] for d in fused_docs[:15]]
                rerank_resp = llm_client.http_client.post(
                    f"{self.settings.REMOTE_INFERENCE_URL.rstrip('/')}/api/rerank",
                    json={"query": query, "candidates": candidate_texts},
                    timeout=float(self.settings.REMOTE_TIMEOUT_SECONDS) * 2,
                )
                if rerank_resp.status_code == 200:
                    reranked_data = rerank_resp.json()
                    ranked_indices = reranked_data.get("ranked_indices", [])
                    if ranked_indices:
                        fused_docs = [fused_docs[i] for i in ranked_indices if i < len(fused_docs)]
                        self.logger.info(f"[GPU Finetune Retrieval] Re-ordered top-{len(fused_docs)} with Fine-Tuned BGE-Reranker-Large")
            except Exception as e:
                self.logger.debug(f"[GPU Finetune Retrieval] Remote reranker skipped ({e}), maintaining RRF order.")

        # 5.1 Final Target Page Scoping: If the query is specifically targeting a single page, scope strictly to that page
        if page_match and pdf_chunks:
            req_page = int(page_match.group(1))
            target_page_chunks = [c for c in pdf_chunks if int(c.get("page_no") or 0) == req_page]
            if target_page_chunks:
                fused_docs = target_page_chunks
                self.logger.info(f"[GPU Finetune Retrieval] Strictly scoped to {len(fused_docs)} chunks from target page {req_page}")
        elif target_markers and pdf_chunks:
            # 5.2 Final Explicit Table Marker Pin (e.g. "Table 1" / "Bảng 1"): ensure exact table & caption chunks survive reranking
            marker_hits = []
            for c in pdf_chunks:
                txt_l = str(c.get("text") or "").lower()
                hits = sum(1 for m in target_markers if m.lower() in txt_l)
                if hits > 0:
                    has_md_tbl = 1 if ("|" in txt_l and "---" in txt_l) else 0
                    marker_hits.append((hits, has_md_tbl, c))
            if marker_hits:
                marker_hits.sort(key=lambda x: (x[0], x[1]), reverse=True)
                pinned = [c for _, _, c in marker_hits[:3]]
                # Also include any extracted Markdown table on the same page(s) as the matching caption
                pinned_pages = {int(c.get("page_no") or 0) for c in pinned if c.get("page_no")}
                for c in pdf_chunks:
                    txt_l = str(c.get("text") or "").lower()
                    if int(c.get("page_no") or 0) in pinned_pages and ("|" in txt_l and "---" in txt_l) and c not in pinned:
                        pinned.append(c)
                existing_ids = {d.get("id") for d in pinned}
                fused_docs = pinned + [d for d in fused_docs if d.get("id") not in existing_ids]
                self.logger.info(f"[GPU Finetune Retrieval] Pinned {len(pinned)} table chunks from pages {sorted(pinned_pages)}")
        elif pdf_chunks and fused_docs:
            # 5.3 Same-Page Continuation Expansion:
            # If the top matched chunk is on a multi-chunk page (e.g. two-column PDF where the problem is in c1
            # and its full solution continues in c2 on the same page), include all chunks from that top page in order.
            top_page = int(fused_docs[0].get("page_no") or 0)
            if top_page > 0:
                same_page_chunks = [c for c in pdf_chunks if int(c.get("page_no") or 0) == top_page]
                if len(same_page_chunks) > 1:
                    same_ids = {c.get("id") for c in same_page_chunks}
                    fused_docs = same_page_chunks + [d for d in fused_docs if d.get("id") not in same_ids]
                    top_k = max(top_k, len(same_page_chunks) + 3)
                    self.logger.info(
                        f"[GPU Finetune Retrieval] Expanded {len(same_page_chunks)} same-page chunks from top page {top_page}"
                    )

        # Deduplicate seen chunks via shared seen_chunks engine
        dedup_res = apply_seen_chunks_dedup(
            seen_chunks,
            fused_docs,
            top_k=top_k,
            retry_count=retry_count,
            output_limit=top_k,
        )
        final_docs = dedup_res["retrieved_docs"]
        no_new_evidence = dedup_res["no_new_evidence"]
        new_seen = dedup_res["seen_chunks"]

        trace = self.log_action(
            "gpu_finetune_retrieval_completed",
            {
                "query": query,
                "retrieved_count": len(final_docs),
                "intent": intent,
                "sub_queries": sub_queries,
                "alpha": alpha,
                "top_k": top_k,
                "no_new_evidence": no_new_evidence,
            },
        )

        return {
            "retrieved_docs": final_docs,
            "sub_queries": sub_queries,
            "required_entities": required_entities,
            "alpha": alpha,
            "top_k": top_k,
            "seen_chunks": new_seen,
            "no_new_evidence": no_new_evidence,
            "reasoning_trace": [trace],
        }
