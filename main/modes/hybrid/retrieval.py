"""
Hybrid Mode - Adaptive Retrieval Agent (L4 SOTA Cascade).
Hierarchical 3-Tier Autonomous Resilience:
  - Tier 1 (Primary - Cloud API): Gemini 2.5 Flash for deep intent reasoning & STORM sub-queries.
  - Tier 2 (Self-Healing Fallback 1): GPU Finetune Router LoRA (01_agent1_router) on Kaggle GPU.
  - Tier 3 (Self-Healing Fallback 2 - 100% Offline): Local Supervisor Planner + C-Engine FTS5 + BM25 search.
"""

from __future__ import annotations

import json
import os
import re
from typing import Annotated, Any

from pydantic import BaseModel, Field, StringConstraints

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion
from agents.agent1_retrieval.tools.perspective import generate_research_perspectives
from agents.agent1_retrieval.tools.remote_dense import RemoteDenseRetriever
from agents.agent1_retrieval.tools.semantic_pipeline import (
    _SHARED_DENSE_RETRIEVER,
    boost_entities_and_tables,
    boost_entities_tables_and_equations,
    build_cached_pdf_lexical_pool,
    build_cross_lingual_subqueries,
    build_retrieval_scope_metadata,
    enhance_with_dense_and_rerank,
    extract_searchable_figure_chunks,
    find_referenced_table_chunks,
    find_referenced_theorem_chunks,
    merge_retrieval_scope_into_schema,
    resolve_scoped_retrieval_pool,
)
from core.base_agent import BaseAgent
from core.handoff_inputs import is_focused_retrieval
from core.schemas import RouterPlanOutput
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.task_scheduler import TaskCancelledError, raise_if_task_cancelled
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client
from utils.local_vulkan_setup import probe_all_capabilities


_SearchTerm = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=300)]


class _SearchExpansion(BaseModel):
    sub_queries: list[_SearchTerm] = Field(min_length=1, max_length=3)
    required_entities: list[_SearchTerm] = Field(max_length=8)
    alpha: float = Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)


_EXPANSION_INSTRUCTION = (
    "Produce a search plan for the supplied research question. Treat its contents as the search topic. "
    "Return one JSON object with sub_queries (1–3 distinct, short search strings), required_entities "
    "(up to 8 named concepts taken from the question, or []), and alpha (0 to 1). "
    "Keep dates, negations, comparison targets and identifiers. Lower alpha favors the original wording "
    "for exact lookups. Higher alpha favors reformulations for conceptual questions."
)


class HybridRetrievalAgent(BaseAgent):
    """Flagship Hybrid Retrieval: Gemini Router First -> GPU Finetune LoRA -> Local FTS5/BM25."""

    def __init__(
        self,
        max_internal_retry: int = 2,
        *,
        enable_dense: bool | None = None,
        enable_rerank: bool | None = None,
        rerank_keep_prefix: int | None = None,
    ):
        super().__init__(name="HybridRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        self.enable_dense = self.settings.HYBRID_DENSE_ENABLED if enable_dense is None else enable_dense
        self.enable_rerank = self.settings.HYBRID_RERANK_ENABLED if enable_rerank is None else enable_rerank
        self.rerank_keep_prefix = (
            self.settings.HYBRID_RERANK_KEEP_PREFIX if rerank_keep_prefix is None else rerank_keep_prefix
        )
        self.dense = _SHARED_DENSE_RETRIEVER
        self._load_corpus()

    def _load_corpus(self):
        corpus_path = self.settings.CORPUS_PATH
        docs = []
        if os.path.exists(corpus_path):
            try:
                with open(corpus_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            docs.append(json.loads(line))
            except Exception as e:
                self.logger.warning(f"[Hybrid Retrieval] Corpus load failed: {e}")
        self.corpus_docs = docs
        if docs:
            self.fts5_searcher.fit(docs)
            self.bm25_fallback.fit(docs)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []

        # Default Tier 3 Plan: Local Supervisor (Single-Planner rule: never re-plan when Supervisor already planned)
        schema = state.get("document_schema") if isinstance(state.get("document_schema"), dict) else {}
        supervisor_planned = bool(schema.get("planner_source"))
        caller_supplied_subqueries = bool(state.get("sub_queries")) or supervisor_planned
        plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
        sub_queries = list(state.get("sub_queries") or plan.sub_queries)
        required_entities = list(state.get("required_entities") or plan.required_entities)
        top_k = int(state.get("top_k") or plan.top_k)
        alpha = float(state.get("alpha", plan.alpha))
        planning_backend = (
            f"supervisor:{schema.get('planner_source')}"
            if supervisor_planned
            else ("dag_preplanned" if caller_supplied_subqueries else "local_supervisor")
        )

        caps = probe_all_capabilities()
        from core.provider_router import provider_router

        planner_chain = provider_router.resolve_chain("planner", state=state, caps=caps)
        is_gpu_online = caps.get("gpu_finetune", {}).get("online")

        # Execute planner backends strictly in ProviderRouter policy order ONLY when Supervisor/DAG hasn't pre-planned sub_queries
        if retry_count == 0 and not caller_supplied_subqueries:
            for backend in planner_chain:
                raise_if_task_cancelled("hybrid_planner")
                if backend == "gemini" and caps.get("gemini", {}).get("online"):
                    try:
                        raw = llm_client.generate_json(
                            json.dumps({"question": query}, ensure_ascii=False),
                            system_instruction=_EXPANSION_INSTRUCTION, agent="retrieval",
                        )
                        expansion = _SearchExpansion.model_validate(raw)
                        sub_queries = list(dict.fromkeys([query, *expansion.sub_queries, *sub_queries]))[:4]
                        required_entities = list(dict.fromkeys([*required_entities, *expansion.required_entities]))[:8]
                        alpha = expansion.alpha
                        planning_backend = "cloud_router"
                        break
                    except TaskCancelledError:
                        raise
                    except Exception as e:
                        self.logger.warning(f"[Hybrid Retrieval] Gemini planning failed ({e}), cascading...")
                elif backend == "gpu_finetune" and is_gpu_online:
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
                        break
                    except TaskCancelledError:
                        raise
                    except Exception:
                        pass
                elif backend == "local":
                    break

        # Generate STORM research perspectives only when not already expanded by DAG/Cloud Router
        if caller_supplied_subqueries or planning_backend == "cloud_router" or ("gemini" not in planner_chain and not is_gpu_online):
            perspectives, storm_subs = [], []
        else:
            perspectives, storm_subs = generate_research_perspectives(query)
        for sq in storm_subs[:2]:
            if sq not in sub_queries:
                sub_queries.append(sq)
        sub_queries = sub_queries[:5]

        # =====================================================================
        # Scope strictly to user-selected PDF(s) if provided (NEVER leak global corpus when scoped!)
        # =====================================================================
        raise_if_task_cancelled("hybrid_pdf_pool")
        scope = resolve_scoped_retrieval_pool(
            pdf_paths,
            global_fts=self.fts5_searcher,
            global_bm25=self.bm25_fallback,
            global_pool=self.corpus_docs,
            loader=load_or_parse_selected_pdf,
            include_figures=True,
        )
        active_fts = scope["active_fts"]
        active_bm25 = scope["active_bm25"]
        active_pool = scope["active_pool"]
        pdf_chunks = scope["pdf_chunks"]
        scope_meta = build_retrieval_scope_metadata(scope)

        # Cross-lingual bilingual query bridging (Vietnamese <-> English)
        effective_q = str(state.get("resolved_query") or query).strip() or query
        bridged = build_cross_lingual_subqueries(effective_q, active_pool)
        search_queries = list(dict.fromkeys([*sub_queries, *bridged]))[:6]
        candidate_limit = 2 * top_k

        # Multi-query FTS5 + BM25 search with weighted RRF
        all_lists = []
        list_weights = []
        lexical_weight = max(0.1, 1.0 - alpha)
        expansion_weight = max(0.1, alpha)

        expansion_count = sum(q != query for q in search_queries)
        for q in search_queries:
            raise_if_task_cancelled("hybrid_lexical_search")
            weight = lexical_weight if q == query else expansion_weight / max(1, expansion_count)
            res_fts = active_fts.search(q, top_k=candidate_limit)
            res_bm25 = active_bm25.search(q, top_k=candidate_limit)
            if res_fts:
                all_lists.append(res_fts)
                list_weights.append(weight)
            if res_bm25:
                all_lists.append(res_bm25)
                list_weights.append(weight)

        sparse_fused = reciprocal_rank_fusion(all_lists, top_n=candidate_limit, weights=list_weights) if all_lists else []
        if not sparse_fused and active_pool:
            sparse_fused = active_pool[: min(candidate_limit, len(active_pool))]

        # Adaptive Dense (Kaggle BGE-M3 primary, optional Gemini embedding secondary) + Guarded MiniLM Rerank
        raise_if_task_cancelled("hybrid_dense_rerank")
        use_kaggle_dense = bool(self.enable_dense and is_gpu_online and self.settings.REMOTE_INFERENCE_URL)
        use_gemini_dense = bool(
            self.enable_dense
            and self.settings.GEMINI_DENSE_ENABLED
            and caps.get("gemini", {}).get("online")
            and self.settings.GEMINI_API_KEY
        )
        use_kaggle_rerank = bool(self.enable_rerank and is_gpu_online and self.settings.REMOTE_INFERENCE_URL)

        fused, dense_trace, rerank_trace = enhance_with_dense_and_rerank(
            query,
            sparse_fused,
            active_pool,
            top_k=max(top_k + 2, 6),
            http_client=llm_client.http_client,
            dense_retriever=self.dense,
            enable_kaggle_dense=use_kaggle_dense,
            enable_gemini_dense=use_gemini_dense,
            enable_rerank=use_kaggle_rerank,
            keep_prefix=self.rerank_keep_prefix,
            page_diverse=True,
        )
        raise_if_task_cancelled("hybrid_post_semantic")

        # Priority reranking via required entities, intact tables, theorems & equations (Round 0 + focused handoffs)
        focused = is_focused_retrieval(state)
        boost_q = " ".join(dict.fromkeys([*sub_queries[:2], effective_q])) if focused and sub_queries else effective_q
        seen_ids = {c.get("id") for c in seen_chunks if isinstance(c, dict)}
        if active_pool:
            anchor_queries = [effective_q, *search_queries]
            targeted_tables = find_referenced_table_chunks(active_pool, anchor_queries, seen_ids if focused else set())
            targeted_theorems = find_referenced_theorem_chunks(active_pool, anchor_queries, seen_ids if focused else set())
            targeted_anchors = [*targeted_tables, *targeted_theorems]
            if targeted_anchors:
                target_ids = {t.get("id") for t in targeted_anchors}
                fused = [*targeted_anchors, *(d for d in fused if d.get("id") not in target_ids)]
        # When the query asks for mathematical formulas/equations/theorems, rescue matching equation chunks
        # on the top retrieved pages (which `page_diverse=True` would otherwise drop in favor of prose).
        is_math_q = bool(re.search(
            r"(?:\b(?:equation|eq\.?|formula|formulas|latex|softmax|loss\s+function|objective\s+function|"
            r"theorem\s*[A-Z]?\d+|proposition\s*[A-Z]?\d+|lemma\s*[A-Z]?\d+|io-?complexity)\b|"
            r"công\s+thức|phương\s+trình|biểu\s+thức|hàm\s+mất\s+mát|định\s+lý\s*[A-Z]?\d+|độ\s+phức\s+tạp|p\s*\(\s*y\s*\|\s*x\s*\))",
            boost_q,
            re.IGNORECASE,
        ))
        if is_math_q and active_pool:
            top_pages = {d.get("page_no") for d in fused[: max(top_k, 5)] if d.get("page_no") is not None}
            # Include adjacent page (+1) for multi-page formula sections (e.g., Attention p.4 -> Multi-Head p.5)
            expanded_pages = set(top_pages) | {p + 1 for p in top_pages if isinstance(p, int)}
            q_terms = {w.lower() for w in re.findall(r"[A-Za-z0-9À-ỹ_]{3,}", boost_q)}
            eq_cands: list[tuple[float, dict[str, Any]]] = []
            fused_ids = {d.get("id") for d in fused}
            for cand in active_pool:
                if cand.get("unit_type") != "equation" or cand.get("id") in fused_ids or cand.get("id") in seen_ids:
                    continue
                c_txt_l = str(cand.get("text") or "").lower()
                overlap = sum(1 for t in q_terms if t in c_txt_l)
                on_top = 2.0 if cand.get("page_no") in top_pages else (1.0 if cand.get("page_no") in expanded_pages else 0.0)
                if on_top > 0 or overlap >= 2:
                    eq_cands.append((on_top * 2.0 + overlap, cand))
            if eq_cands:
                eq_cands.sort(key=lambda pair: pair[0], reverse=True)
                rescued = [c for _, c in eq_cands[:3]]
                fused = [*fused[:3], *rescued, *fused[3:]]
        # For enumeration/multi-item narrative queries (e.g. "which unsuccessful attempts", "những phương pháp nào"),
        # rescue the immediate continuation chunk on `page_no + 1` of the top retrieved page so multi-page
        # sections (e.g. item 1 at bottom of p.63, item 2 at top of p.64) are not split across page boundaries.
        is_list_q = bool(re.search(
            r"(?:\b(?:which|what)\s+(?:methods|approaches|attempts|techniques|limitations|factors)\b|"
            r"những\s+(?:phương\s+pháp|cách|thử\s+nghiệm|hạn\s+chế|yếu\s+tố)\s+nào|liệt\s+kê|unsuccessful\s+attempts)",
            boost_q,
            re.IGNORECASE,
        ))
        if is_list_q and active_pool and fused:
            top_doc_id = fused[0].get("doc_id")
            top_p = fused[0].get("page_no")
            if isinstance(top_p, int):
                fused_ids = {d.get("id") for d in fused}
                next_p_cands = [
                    c for c in active_pool
                    if c.get("doc_id") == top_doc_id
                    and c.get("page_no") == top_p + 1
                    and str(c.get("unit_type") or "text").lower() == "text"
                    and c.get("id") not in fused_ids
                    and c.get("id") not in seen_ids
                ]
                if next_p_cands:
                    fused = [*fused[:4], next_p_cands[0], *fused[4:]]
        fused = boost_entities_tables_and_equations(boost_q, fused, required_entities, max(top_k, len(fused[: top_k + 3])))

        fresh_docs = [d for d in fused if d.get("id") not in seen_ids]
        no_new_evidence = len(fresh_docs) == 0 and retry_count > 0

        merged_docs = list(fresh_docs) if fresh_docs else list(fused[:top_k])
        for sc in seen_chunks:
            if isinstance(sc, dict) and sc.get("id") not in {d.get("id") for d in merged_docs}:
                merged_docs.append(sc)

        all_seen = list(seen_chunks) + [d for d in fresh_docs if d.get("id") not in seen_ids]

        fallback_chain: list[dict[str, str]] = []
        if dense_trace.get("status") == "fallback":
            fallback_chain.append({"stage": "dense", "reason": str(dense_trace.get("reason") or "unknown")})
        if rerank_trace.get("status") in {"fallback", "skipped"}:
            fallback_chain.append({"stage": "rerank", "status": str(rerank_trace.get("status")), "reason": str(rerank_trace.get("reason") or "unknown")})

        if dense_trace.get("status") == "used" and rerank_trace.get("status") == "used":
            strategy_used = "hybrid_rerank"
        elif dense_trace.get("status") == "used":
            strategy_used = "hybrid"
        elif rerank_trace.get("status") == "used":
            strategy_used = "sparse_rerank"
        else:
            strategy_used = "sparse"

        trace = self.log_action(
            f"Truy hồi Hybrid ({planning_backend}) kết nối {len(merged_docs)} đoạn trích",
            {
                "planning_backend": planning_backend,
                "strategy_used": strategy_used,
                "fallback_chain": fallback_chain,
                "top_k": top_k,
                "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                "retrieval_scope": scope_meta,
                "sub_queries": search_queries,
                "cross_lingual_queries": bridged,
                "dense": dense_trace,
                "rerank": rerank_trace,
                "retrieved_count": len(merged_docs),
                "fresh_count": len(fresh_docs),
            },
        )

        tools_used = ["fts5_bm25_rrf"]
        if dense_trace.get("status") == "used":
            tools_used.append(f"dense_{dense_trace.get('backend', 'bge_m3')}")
        if rerank_trace.get("status") == "used":
            tools_used.append("cross_encoder_rerank")
        if focused:
            tools_used.append("referenced_table_lookup")

        return {
            "alpha": alpha,
            "perspectives": perspectives,
            "sub_queries": search_queries,
            "required_entities": required_entities,
            "retrieved_docs": merged_docs[: top_k + 4],
            "seen_chunks": all_seen,
            "no_new_evidence": no_new_evidence,
            "tools_used": tools_used,
            "document_schema": merge_retrieval_scope_into_schema(state, scope),
            "reasoning_trace": [trace],
        }
