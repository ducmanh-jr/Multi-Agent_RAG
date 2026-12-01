"""
GPU Max Mode - Batch 32B Reasoning Fact Checker Agent (L3-L4 on Dual T4).
Combines:
  1. Deterministic Numerical & Date Guard.
  2. Single-Call Batch CoT Verification on Qwen3-32B-AWQ / QwQ-32B-AWQ.
"""

from __future__ import annotations

import json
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


class GPUMaxFactCheckerAgent(BaseAgent):
    """Fact Checker Agent utilizing Kaggle Dual T4 32B Batch CoT Judge + Numeric/Provenance Guard."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUMaxFactCheckerAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        answer = state.get("answer", "")
        raw_claims = state.get("claims", []) or []
        evidence_spans = state.get("evidence_spans", []) or []
        source_units = state.get("source_units", []) or []
        retrieved_docs = state.get("retrieved_docs", []) or []

        if not answer.strip():
            return build_empty_answer_fact_check_result(
                query,
                verifier_model_family="qwen3_32b_awq",
                reasoning_trace=[self.log_action("aborted", {"reason": "empty_answer"})],
            )

        # Zero-Hallucination Honest Refusal & Disparate Thematic Approval Guard
        if is_honest_refusal_response(
            answer,
            extra_markers=("bài báo độc lập", "không có mối liên hệ", "hai lĩnh vực độc lập"),
        ):
            verified = [
                ClaimCheckResult(
                    claim_id="claim_honest_refusal",
                    claim_text=answer[:120],
                    status="SUPPORT",
                    reason="Hệ thống từ chối trung thực hoặc so sánh đối chiếu độc lập (Zero Hallucination).",
                    confidence_score=1.0,
                ).to_dict()
            ]
            return build_honest_refusal_fact_check_result(
                verified_claims=verified,
                verifier_model_family="qwen3_32b_awq",
                reasoning_trace=[self.log_action("honest_refusal_approved", {"status": "SUPPORT"})],
            )

        combined_units = list(source_units) if source_units else list(retrieved_docs)
        claims = split_answer_into_atomic_claims(answer, combined_units, existing_claims=raw_claims)
        full_context = "\n\n".join(str(u.get("text", "")) for u in combined_units[:8])

        self.logger.info(f"[GPU Max FactChecker] Batch 32B CoT validation on {len(claims)} claims.")

        verified: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        gaps: list[dict[str, Any]] = []
        pending_claims: list[dict[str, Any]] = []

        # 1. Deterministic Numerical & Date Guard (missing numbers -> NOT_ENOUGH_INFO)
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
                        reason=f"Sai lệch số liệu/thời gian không có trong ngữ cảnh: {', '.join(missing_nums)}",
                        numerical_passed=num_ok,
                        dates_passed=date_ok,
                        confidence_score=0.2,
                    ).to_dict()
                )
                gaps.append(
                    EvidenceGap(
                        missing_aspect=f"Kiểm chứng số liệu {', '.join(missing_nums)}",
                        suggested_query=f"{query} {' '.join(missing_nums)}".strip(),
                    ).to_dict()
                )
            else:
                pending_claims.append(c)

        # 2. Single-Call Batch 32B Verification
        if pending_claims and self.settings.REMOTE_INFERENCE_URL:
            claims_payload = [{"claim_id": c.get("id", f"claim_{i+1}"), "claim_text": c.get("text", "")} for i, c in enumerate(pending_claims)]
            batch_prompt = (
                f"Đối soát TẤT CẢ các mệnh đề sau với Tài liệu ngữ cảnh:\n"
                f"{json.dumps(claims_payload, ensure_ascii=False)}\n\n"
                f"Tài liệu ngữ cảnh:\n{full_context[:4500]}\n\n"
                f'Chỉ trả về JSON: {{"results": [{{"claim_id": "claim_1", "status": "SUPPORT"|"CONTRADICT"|"NOT_ENOUGH_INFO", "rationale": "..."}}]}}'
            )
            try:
                res_32b = llm_client.call_gpu_max_32b(
                    prompt=batch_prompt,
                    enable_thinking=False,
                    temperature=0.1,
                    max_tokens=1024,
                    json_mode=True,
                )
                parsed = res_32b.get("parsed") or {}
                if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
                    rmap: dict[str, dict[str, Any]] = {}
                    dup_ids: set[str] = set()
                    for r in parsed["results"]:
                        if not isinstance(r, dict):
                            continue
                        r_cid = str(r.get("claim_id") or "").strip()
                        if not r_cid:
                            continue
                        if r_cid in rmap:
                            dup_ids.add(r_cid)
                        else:
                            rmap[r_cid] = r

                    for c in pending_claims:
                        cid = str(c.get("id") or "").strip()
                        ctext = str(c.get("text", ""))
                        if not cid or cid in dup_ids or cid not in rmap:
                            rejected.append(
                                ClaimCheckResult(
                                    claim_id=cid or "missing_claim_id",
                                    claim_text=ctext,
                                    status="NOT_ENOUGH_INFO",
                                    reason="Verdict missing or ambiguous claim_id (fail-closed).",
                                ).to_dict()
                            )
                            gaps.append(EvidenceGap(missing_aspect=ctext[:90], suggested_query=f"{query} {ctext[:45]}").to_dict())
                            continue

                        item = rmap[cid]
                        st = str(item.get("status") or "").strip().upper()
                        rat = str(item.get("rationale") or "").strip()
                        if st == "SUPPORT":
                            verified.append(ClaimCheckResult(claim_id=cid, claim_text=ctext, status="SUPPORT", reason=rat or "Verified by Qwen3-32B-AWQ Judge").to_dict())
                        elif st in ("CONTRADICT", "REFUTE", "REFUTED"):
                            rejected.append(ClaimCheckResult(claim_id=cid, claim_text=ctext, status="CONTRADICT", reason=rat or "Contradicts source evidence.").to_dict())
                            gaps.append(EvidenceGap(missing_aspect=ctext[:90], suggested_query=f"{query} {ctext[:45]}").to_dict())
                        else:
                            rejected.append(ClaimCheckResult(claim_id=cid, claim_text=ctext, status="NOT_ENOUGH_INFO", reason=rat or f"Invalid or missing verdict status: {st!r} (fail-closed).").to_dict())
                            gaps.append(EvidenceGap(missing_aspect=ctext[:90], suggested_query=f"{query} {ctext[:45]}").to_dict())
                else:
                    det_v, det_r, det_g = deterministic_verify_claims(pending_claims, combined_units, query=query)
                    verified.extend(det_v)
                    rejected.extend(det_r)
                    gaps.extend(det_g)
            except Exception:
                det_v, det_r, det_g = deterministic_verify_claims(pending_claims, combined_units, query=query)
                verified.extend(det_v)
                rejected.extend(det_r)
                gaps.extend(det_g)
        elif pending_claims:
            det_v, det_r, det_g = deterministic_verify_claims(pending_claims, combined_units, query=query)
            verified.extend(det_v)
            rejected.extend(det_r)
            gaps.extend(det_g)

        res = finalize_fact_check_contract(
            query=query,
            verified_claims=verified,
            rejected_claims=rejected,
            evidence_gaps=gaps,
            evidence_spans=evidence_spans,
            source_units=combined_units,
            full_context_text=full_context,
            context_coverage=state.get("context_coverage"),
            verifier_model_family="qwen3_32b_awq",
        )

        trace = self.log_action(
            "gpu_max_fact_check_completed",
            {
                "verified_count": len(res["verified_claims"]),
                "rejected_count": len(res["rejected_claims"]),
                "gpu": "Dual_T4_32B_TP2",
                "evidence_status": res["evidence_status"],
                "label": res["fact_check_label"],
            },
        )
        res["reasoning_trace"] = [trace]
        return res


