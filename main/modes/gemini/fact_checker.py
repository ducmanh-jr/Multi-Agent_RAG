"""
Gemini Mode - Batch NLI Fact Checker Agent (L3-L4, Quota-Optimized).
Evaluates ALL atomic claims in a SINGLE Batch JSON Gemini API Call (instead of 8 sequential calls),
combined with deterministic Numeric & Date Pre-Verification and automatic EvidenceGap generation.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents.agent4_fact_checker.core import (
    build_empty_answer_fact_check_result,
    build_honest_refusal_fact_check_result,
    is_honest_refusal_response,
)
from core.base_agent import BaseAgent
from core.state import AgentState, ClaimCheckResult, EvidenceGap
from core.verifier import (
    check_numerical_and_date_consistency,
    deterministic_verify_claims,
    finalize_fact_check_contract,
    split_answer_into_atomic_claims,
)
from utils.llm_client import llm_client


class GeminiFactCheckerAgent(BaseAgent):
    """Fact Checker Agent using a Single-Call Batch Gemini NLI Judge + Numeric/Date/Provenance Guard."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GeminiFactCheckerAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        answer = state.get("answer", "")
        raw_claims = state.get("claims", []) or []
        evidence_spans = state.get("evidence_spans", []) or []
        source_units = state.get("source_units", []) or []
        retrieved_docs = state.get("retrieved_docs", []) or []

        if not answer.strip():
            return build_empty_answer_fact_check_result(
                query,
                verifier_model_family="gemini_flash",
                reasoning_trace=[self.log_action("aborted", {"reason": "empty_answer"})],
            )

        # Zero Hallucination: honest refusal and thematic comparison verification
        ans_clean = answer.strip().lower()
        is_honest_refusal = (
            "đánh giá tương quan:" in ans_clean
            or "không cùng một hệ quy chiếu" in ans_clean
            or (
                is_honest_refusal_response(
                    answer,
                    extra_markers=("không tìm thấy thông tin", "tài liệu hiện tại không cung cấp đủ thông tin"),
                )
                and len(ans_clean.split()) < 60
            )
        )
        if is_honest_refusal:
            return build_honest_refusal_fact_check_result(
                verified_claims=[
                    ClaimCheckResult(
                        claim_id="claim_1",
                        claim_text="Tài liệu được chọn đối chiếu khách quan phạm vi và nội dung cốt lõi của từng tài liệu.",
                        status="SUPPORT",
                        reason="Xác nhận đối chiếu khách quan giữa các tài liệu không cùng hệ quy chiếu chuyên môn (Zero Hallucination).",
                        confidence_score=1.0,
                    ).to_dict()
                ],
                verifier_model_family="gemini_flash",
                reasoning_trace=[self.log_action("thematic_comparison_verified", {"status": "support"})],
            )

        combined_units = list(source_units) if source_units else list(retrieved_docs)
        claims = split_answer_into_atomic_claims(answer, combined_units, existing_claims=raw_claims)
        full_context = "\n\n".join(
            f"[Unit {u.get('id', idx+1)} | Trang {u.get('page_no', 1)}]: {u.get('text', '')}"
            for idx, u in enumerate(combined_units[:20])
        )

        self.logger.info(f"[Gemini FactChecker] Batch-evaluating {len(claims)} claims in 1 Gemini NLI call.")

        verified: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        gaps: list[dict[str, Any]] = []
        pending_for_batch: list[dict[str, Any]] = []

        # 1. Deterministic Numerical & Date Guard first (missing numbers -> NOT_ENOUGH_INFO)
        for c in claims[:8]:
            c_text = str(c.get("claim_text") or c.get("text") or "").strip()
            c_id = str(c.get("id") or "claim")
            num_ok, date_ok, missing_nums = check_numerical_and_date_consistency(c_text, full_context)
            if not (num_ok and date_ok):
                rejected.append(
                    ClaimCheckResult(
                        claim_id=c_id,
                        claim_text=c_text,
                        status="NOT_ENOUGH_INFO",
                        reason=f"Sai lệch số liệu/thời gian không khớp ngữ cảnh: {', '.join(missing_nums)}",
                        numerical_passed=num_ok,
                        dates_passed=date_ok,
                        confidence_score=0.2,
                    ).to_dict()
                )
                gaps.append(
                    EvidenceGap(
                        missing_aspect=f"Kiểm chứng số liệu {', '.join(missing_nums)}: {c_text[:80]}",
                        suggested_query=f"{query} {' '.join(missing_nums)}".strip(),
                    ).to_dict()
                )
            else:
                pending_for_batch.append(c)

        # 2. Single-Call Batch Gemini NLI Verification for all pending claims
        if pending_for_batch:
            claims_json_list = [
                {"claim_id": c.get("id", f"claim_{i+1}"), "claim_text": c.get("text", "")}
                for i, c in enumerate(pending_for_batch)
            ]
            batch_prompt = f"""Bạn là Thẩm phán Khoa học NLI (Gemini Agent 4 - Batch Verifier).
Hãy đối soát TẤT CẢ các nhận định dưới đây với Tài liệu ngữ cảnh trong 1 lần duy nhất.

Danh sách nhận định cần kiểm tra:
{json.dumps(claims_json_list, ensure_ascii=False, indent=2)}

Tài liệu ngữ cảnh:
{full_context[:5000]}

YÊU CẦU TRẢ VỀ ĐÚNG ĐỊNH DẠNG JSON HỢP LỆ:
{{
  "results": [
    {{
      "claim_id": "claim_1",
      "status": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO",
      "rationale": "Giải thích ngắn gọn kèm dẫn chứng trang/đoạn"
    }}
  ]
}}
"""
            batch_parsed = None
            try:
                res_text = llm_client._call_gemini(
                    prompt=batch_prompt,
                    temperature=0.1,
                    max_tokens=1024,
                    json_mode=True,
                )
                if res_text:
                    from utils.json_repair import extract_and_parse_json
                    batch_parsed = extract_and_parse_json(res_text)
            except Exception as exc:
                self.logger.warning(f"[Gemini FactChecker] Batch NLI call fallback to deterministic verifier ({exc})")

            if isinstance(batch_parsed, dict) and isinstance(batch_parsed.get("results"), list):
                res_map: dict[str, dict[str, Any]] = {}
                dup_ids: set[str] = set()
                for item in batch_parsed["results"]:
                    if not isinstance(item, dict):
                        continue
                    r_cid = str(item.get("claim_id") or "").strip()
                    if not r_cid:
                        continue
                    if r_cid in res_map:
                        dup_ids.add(r_cid)
                    else:
                        res_map[r_cid] = item

                for c in pending_for_batch:
                    cid = str(c.get("id") or "").strip()
                    ctext = str(c.get("text", ""))
                    if not cid or cid in dup_ids or cid not in res_map:
                        rejected.append(
                            ClaimCheckResult(
                                claim_id=cid or "missing_claim_id",
                                claim_text=ctext,
                                status="NOT_ENOUGH_INFO",
                                reason="Verdict missing or ambiguous claim_id (fail-closed).",
                            ).to_dict()
                        )
                        gaps.append(
                            EvidenceGap(
                                missing_aspect=ctext[:100],
                                suggested_query=f"{query} {ctext[:50]}".strip(),
                            ).to_dict()
                        )
                        continue

                    item = res_map[cid]
                    raw_status = str(item.get("status") or "").strip().upper()
                    rationale = str(item.get("rationale") or "").strip()
                    if raw_status == "SUPPORT":
                        verified.append(
                            ClaimCheckResult(
                                claim_id=cid,
                                claim_text=ctext,
                                status="SUPPORT",
                                reason=rationale or "Được hỗ trợ bởi tài liệu ngữ cảnh.",
                            ).to_dict()
                        )
                    else:
                        status_norm = "CONTRADICT" if raw_status in ("CONTRADICT", "REFUTE", "REFUTED") else "NOT_ENOUGH_INFO"
                        rejected.append(
                            ClaimCheckResult(
                                claim_id=cid,
                                claim_text=ctext,
                                status=status_norm,
                                reason=rationale or f"Verdict không hợp lệ hoặc thiếu bằng chứng: {raw_status!r} (fail-closed).",
                            ).to_dict()
                        )
                        gaps.append(
                            EvidenceGap(
                                missing_aspect=ctext[:100],
                                suggested_query=f"{query} {ctext[:50]}".strip(),
                            ).to_dict()
                        )
            else:
                det_ver, det_rej, det_gaps = deterministic_verify_claims(
                    pending_for_batch, combined_units, query=query
                )
                verified.extend(det_ver)
                rejected.extend(det_rej)
                gaps.extend(det_gaps)

        res = finalize_fact_check_contract(
            query=query,
            verified_claims=verified,
            rejected_claims=rejected,
            evidence_gaps=gaps,
            evidence_spans=evidence_spans,
            source_units=combined_units,
            full_context_text=full_context,
            context_coverage=state.get("context_coverage"),
            verifier_model_family="gemini_flash",
        )

        trace = self.log_action(
            "gemini_fact_check_completed",
            {
                "engine": "Gemini_Batch_NLI_1Call",
                "verified_count": len(res["verified_claims"]),
                "rejected_count": len(res["rejected_claims"]),
                "evidence_status": res["evidence_status"],
                "label": res["fact_check_label"],
            },
        )
        res["reasoning_trace"] = [trace]
        return res
