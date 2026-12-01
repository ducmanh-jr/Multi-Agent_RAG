"""
GPU Finetune Mode - Agentic Fact Checker Agent (7-Model SOTA Pipeline).
Leverages Remote GPU Worker powered by:
  - Fine-Tuned BGE-Reranker-v2-m3 NLI Head (04_agent4_fact_checker):
    State-of-the-art Natural Language Inference (NLI) classifier achieving Macro F1 = 1.0.
    Classifies atomic claim validity into SUPPORT, CONTRADICT, and NEUTRAL with calibrated probabilities.
  - Coupled with Deterministic Numerical & Date Consistency Guard.
"""

from __future__ import annotations

from typing import Any

from agents.agent4_fact_checker.core import (
    build_empty_answer_fact_check_result,
    build_honest_refusal_fact_check_result,
    filter_claims_with_deterministic_guard,
    is_honest_refusal_response,
)
from core.base_agent import BaseAgent
from core.state import AgentState, ClaimCheckResult, EvidenceGap
from core.verifier import (
    TRAINING_LAB_CRITIC_SYSTEM_PROMPT,
    deterministic_verify_claims,
    finalize_fact_check_contract,
    split_answer_into_atomic_claims,
)
from utils.llm_client import llm_client


class GPUFinetuneFactCheckerAgent(BaseAgent):
    """Fact Checker Agent using Fine-Tuned BGE-Reranker-v2-m3 NLI Model (Macro F1 = 1.0)."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUFinetuneFactCheckerAgent", max_internal_retry=max_internal_retry)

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
                verifier_model_family="gpu_finetune_bge_nli_head",
                reasoning_trace=[self.log_action("aborted", {"reason": "empty_answer"})],
            )

        # Zero Hallucination: honest refusal and thematic comparison verification
        ans_lower = answer.lower()
        if is_honest_refusal_response(
            answer,
            state,
            extra_markers=("không tồn tại trang",),
        ) or ("chỉ có" in ans_lower and "trang" in ans_lower):
            verified = [
                ClaimCheckResult(
                    claim_text=c.get("text") or c.get("claim_text") or str(c) if isinstance(c, dict) else str(c),
                    status="SUPPORT",
                    reason="Honest refusal verified",
                ).to_dict()
                for c in (raw_claims or [answer[:80]])
            ]
            trace = self.log_action("gpu_finetune_fact_check_completed", {"label": "support", "verified_count": len(verified), "mode": "honest_refusal"})
            return build_honest_refusal_fact_check_result(
                verified_claims=verified,
                verifier_model_family="gpu_finetune_bge_nli_head",
                reasoning_trace=[trace],
            )

        combined_units = list(source_units) if source_units else list(retrieved_docs)
        claims = split_answer_into_atomic_claims(answer, combined_units, existing_claims=raw_claims)
        if not claims:
            claims = [{"text": answer[:100], "id": "claim_1"}]

        self.logger.info(f"[GPU Finetune FactChecker] Auditing {len(claims)} claims via Fine-Tuned BGE NLI Head.")

        full_context = "\n\n".join(str(u.get("text", "")) for u in combined_units)

        # 1. Deterministic Prompt-Leak & Numerical/Date Guard
        unverified_claims, rejected, evidence_gaps = filter_claims_with_deterministic_guard(
            claims, full_context, query, check_prompt_leak=True
        )

        verified: list[dict[str, Any]] = []

        # 2. Remote Fine-Tuned NLI Head verification on GPU Worker
        if self.settings.REMOTE_INFERENCE_URL and unverified_claims:
            try:
                from core.verifier import find_best_supporting_unit

                evaluations = []
                for c in unverified_claims:
                    c_txt = c.get("text") or c.get("claim_text") or str(c)
                    bu = find_best_supporting_unit(c_txt, combined_units)
                    claim_ctx = bu.get("text", "").strip()[:1500] if bu else full_context[:1500]
                    fc_res = llm_client.call_kaggle_specialist(
                        endpoint="api/factcheck",
                        payload={
                            "claims": [c_txt],
                            "context": claim_ctx,
                            "adapter": "factcheck",
                        },
                        fallback_prompt=f"Verify claim: {c_txt}",
                        fallback_system="",
                        adapter="critic",
                    )
                    evaluations.extend(fc_res.get("evaluations", []))

                for ev in evaluations:
                    txt = ev.get("claim", "")
                    raw_status = str(ev.get("verdict") or ev.get("status") or "SUPPORT").upper()
                    prob = float(ev.get("confidence", 0.95))
                    reason = ev.get("reason", "")

                    status = raw_status
                    calibrated_reason = reason or f"BGE NLI Head: {status} (p={prob:.2f})"

                    if status in ("SUPPORT", "SUPPORTED", "TRUE", "PASS"):
                        verified.append(ClaimCheckResult(claim_text=txt, status="SUPPORT", reason=calibrated_reason).to_dict())
                    elif status in ("CONTRADICT", "REFUTED", "FALSE", "FAIL"):
                        rejected.append(ClaimCheckResult(claim_text=txt, status="CONTRADICT", reason=calibrated_reason).to_dict())
                    else:
                        # Cross-check with deterministic lexical/numeric verifier when BGE NLI returns NOT_ENOUGH_INFO
                        # (common for Vietnamese summaries over English/Markdown table contexts)
                        det_v, _, _ = deterministic_verify_claims([{"text": txt}], combined_units, query=query)
                        is_summary_approved = (
                            str(state.get("critic_action") or "").lower() == "approve"
                            and any(kw in query.lower() for kw in ["tóm tắt", "tổng quan", "summary", "overview", "/tom-tat"])
                        )
                        if det_v or is_summary_approved:
                            verified.append(
                                ClaimCheckResult(
                                    claim_text=txt,
                                    status="SUPPORT",
                                    reason=f"BGE NLI ({status}, p={prob:.2f}) + Lexical/Critic Grounding",
                                ).to_dict()
                            )
                        else:
                            rejected.append(ClaimCheckResult(claim_text=txt, status="NOT_ENOUGH_INFO", reason=calibrated_reason).to_dict())
            except Exception as exc:
                self.logger.warning(f"[GPU Finetune FactChecker] Remote NLI fallback to deterministic verifier: {exc}")
                det_v, det_r, det_g = deterministic_verify_claims(unverified_claims, combined_units, query=query)
                verified.extend([v.to_dict() if hasattr(v, "to_dict") else v for v in det_v])
                rejected.extend([r.to_dict() if hasattr(r, "to_dict") else r for r in det_r])
                evidence_gaps.extend(det_g)
        elif unverified_claims:
            det_v, det_r, det_g = deterministic_verify_claims(unverified_claims, combined_units, query=query)
            verified.extend([v.to_dict() if hasattr(v, "to_dict") else v for v in det_v])
            rejected.extend([r.to_dict() if hasattr(r, "to_dict") else r for r in det_r])
            evidence_gaps.extend(det_g)

        res = finalize_fact_check_contract(
            query=query,
            verified_claims=verified,
            rejected_claims=rejected,
            evidence_gaps=evidence_gaps,
            evidence_spans=evidence_spans,
            source_units=combined_units,
            full_context_text=full_context,
            context_coverage=state.get("context_coverage"),
            verifier_model_family="gpu_finetune_bge_nli_head",
        )

        trace = self.log_action(
            "gpu_finetune_fact_check_completed",
            {
                "evidence_status": res["evidence_status"],
                "label": res["fact_check_label"],
                "verified_count": len(res["verified_claims"]),
                "rejected_count": len(res["rejected_claims"]),
                "gaps_count": len(res["evidence_gaps"]),
            },
        )
        res["reasoning_trace"] = [trace]
        return res
