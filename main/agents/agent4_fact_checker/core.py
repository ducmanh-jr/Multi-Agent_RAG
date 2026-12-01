"""Shared Fact-Checker Core helpers (Phase 5C consolidation).

Extracts duplicated empty-answer abort, honest-refusal / out-of-domain guard,
and deterministic prompt-leak / numerical / date pre-check logic across modes
while preserving each mode's NLI backend and Hybrid's zero-Gemini cascade.
"""

from __future__ import annotations

from typing import Any

from core.state import ClaimCheckResult, EvidenceGap
from core.verifier import check_numerical_and_date_consistency


_DEFAULT_REFUSAL_MARKERS = (
    "hoàn toàn không được đề cập",
    "hoàn toàn không đề cập",
    "không được đề cập",
    "đánh giá tương quan:",
    "không cùng một hệ quy chiếu",
)

_PROMPT_LEAK_MARKERS = (
    "đọc hiểu ngữ cảnh (context)",
    "trả lời câu hỏi (question)",
    "quy tắc bắt buộc",
    "academic rag summarizer",
)


def build_empty_answer_fact_check_result(
    query: str,
    *,
    verifier_model_family: str | None = None,
    missing_aspect: str | None = None,
    include_empty_claims: bool = False,
    reasoning_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Builds the standardized NOT_FOUND / not_enough_info contract when answer is empty."""
    result: dict[str, Any] = {
        "evidence_status": "NOT_FOUND",
        "processing_status": "SUCCESS",
        "fact_check_label": "not_enough_info",
        "verified_claims": [],
        "rejected_claims": [],
        "evidence_gaps": [
            EvidenceGap(
                missing_aspect=missing_aspect if missing_aspect is not None else query,
                suggested_query=query,
            ).to_dict()
        ],
        "reasoning_trace": list(reasoning_trace or []),
    }
    if include_empty_claims:
        result["claims"] = []
    if verifier_model_family is not None:
        result["verifier_model_family"] = verifier_model_family
    return result


def is_honest_refusal_response(
    answer: str,
    state: dict[str, Any] | None = None,
    *,
    extra_markers: tuple[str, ...] = (),
) -> bool:
    """Detects an honest out-of-domain refusal or disparate-domain comparison response."""
    ans_lower = (answer or "").lower()
    if any(marker in ans_lower for marker in _DEFAULT_REFUSAL_MARKERS):
        return True
    if extra_markers and any(marker in ans_lower for marker in extra_markers):
        return True
    if state:
        critic_fb = state.get("critic_feedback") or {}
        if isinstance(critic_fb, dict) and critic_fb.get("reason") == "out_of_domain":
            return True
        if state.get("critic_action") == "out_of_domain" or state.get("is_out_of_domain"):
            return True
        if state.get("answer_status") == "NOT_FOUND_IN_DOCUMENT":
            return True
    return False


def build_honest_refusal_fact_check_result(
    *,
    verified_claims: list[dict[str, Any]],
    verifier_model_family: str | None = None,
    reasoning_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Builds the standardized Zero-Hallucination honest-refusal SUPPORT result."""
    result: dict[str, Any] = {
        "evidence_status": "NOT_FOUND",
        "processing_status": "SUCCESS",
        "fact_check_label": "support",
        "verified_claims": list(verified_claims),
        "rejected_claims": [],
        "evidence_gaps": [],
        "reasoning_trace": list(reasoning_trace or []),
    }
    if verifier_model_family is not None:
        result["verifier_model_family"] = verifier_model_family
    return result


def filter_claims_with_deterministic_guard(
    claims: list[Any],
    full_context: str,
    query: str,
    *,
    check_prompt_leak: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Runs prompt-leak + numerical/date consistency pre-checks before NLI/LLM calls.

    Returns:
        (passed_claims, rejected_claims, evidence_gaps)
    """
    passed_claims: list[dict[str, Any]] = []
    rejected_claims: list[dict[str, Any]] = []
    evidence_gaps: list[dict[str, Any]] = []

    for c in claims:
        if isinstance(c, dict):
            c_text = str(c.get("claim_text") or c.get("text") or c.get("claim") or c)
            c_id = str(c.get("id") or "claim")
        else:
            c_text = str(c)
            c_id = "claim"

        low_c = c_text.lower()
        if check_prompt_leak and any(marker in low_c for marker in _PROMPT_LEAK_MARKERS):
            rejected_claims.append(
                ClaimCheckResult(
                    claim_id=c_id,
                    claim_text=c_text,
                    status="NOT_ENOUGH_INFO",
                    reason="Phát hiện rò rỉ câu lệnh huấn luyện (prompt-leak), không phải nội dung từ tài liệu.",
                    numerical_passed=False,
                    dates_passed=False,
                ).to_dict()
            )
            evidence_gaps.append(EvidenceGap(missing_aspect=c_text[:100], suggested_query=query).to_dict())
            continue

        num_ok, date_ok, missing_nums = check_numerical_and_date_consistency(c_text, full_context)
        if not (num_ok and date_ok):
            rejected_claims.append(
                ClaimCheckResult(
                    claim_id=c_id,
                    claim_text=c_text,
                    status="NOT_ENOUGH_INFO",
                    reason=f"Sai lệch số liệu/thời gian không khớp ngữ cảnh: {', '.join(missing_nums)}",
                    numerical_passed=num_ok,
                    dates_passed=date_ok,
                ).to_dict()
            )
            evidence_gaps.append(
                EvidenceGap(
                    missing_aspect=c_text[:100],
                    suggested_query=f"{query} {' '.join(missing_nums)}".strip(),
                ).to_dict()
            )
        else:
            passed_claims.append(c if isinstance(c, dict) else {"text": c_text, "id": c_id})

    return passed_claims, rejected_claims, evidence_gaps
