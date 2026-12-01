"""Shared Summarizer Core helpers (Phase 5D consolidation).

Extracts duplicated Out-of-Domain guard, fail-closed Critic gate,
inline-citation / trailing-bracket cleanup, and CPU extractive fallback
across Summarizer modes while preserving each mode's LLM generator/critic
backend and Hybrid's zero-Gemini cascade.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from agents.agent3_summarizer.components.critic import (
    build_verification_failed_state,
    evaluate_critic_contract,
)
from core.verifier import ensure_inline_citations
from utils.domain_guard import build_out_of_domain_response, check_out_of_domain


def run_out_of_domain_guard(
    query: str,
    source_units: list[Any],
    *,
    model_family: str,
    thinking_trace: str | None = None,
    trace_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Checks out-of-domain status and returns a standardized refusal payload if triggered."""
    clean_q = (query or "").strip()
    is_ood, ood_reason = check_out_of_domain(clean_q, source_units)
    if not is_ood:
        return None
    res = build_out_of_domain_response(clean_q, model_family=model_family)
    if thinking_trace is not None:
        res["thinking_trace"] = thinking_trace.format(ood_reason=ood_reason)
    if trace_fn is not None:
        res["reasoning_trace"] = [trace_fn(ood_reason)]
    return res


def run_fail_closed_critic_gate(
    answer: str,
    claims: list[Any],
    evidence_spans: list[Any],
    *,
    context_coverage: dict[str, Any],
    model_family: str,
    precomputed_critic_data: dict[str, Any] | None = None,
    trace_fn: Callable[[str], dict[str, Any]] | None = None,
    fallback_answer: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Evaluates the fail-closed Critic contract and builds VERIFICATION_FAILED state if rejected."""
    critic_res = evaluate_critic_contract(
        answer,
        claims,
        evidence_spans,
        precomputed_critic_data=precomputed_critic_data,
    )
    if critic_res.get("processing_status") == "VERIFICATION_FAILED":
        reason = critic_res.get("error_message") or "Critic verification failed"
        fail_trace = trace_fn(reason) if trace_fn is not None else None
        failed_state = build_verification_failed_state(
            answer=fallback_answer if fallback_answer is not None else answer,
            reason=reason,
            context_coverage=context_coverage,
            model_family=model_family,
            trace=fail_trace,
        )
        return failed_state, critic_res
    return None, critic_res


def finalize_summarizer_answer(
    answer: str,
    source_units: list[Any],
    evidence_spans: list[Any],
    *,
    strip_direct_answer_prefix: bool = False,
) -> str:
    """Attaches inline [i] citations and strips trailing unclosed brackets/prefixes."""
    text = (answer or "").strip()
    if strip_direct_answer_prefix and text:
        text = re.sub(r"^>\s*\*\*Câu trả lời trực tiếp:\*\*\s*", "", text, flags=re.IGNORECASE).strip()
    cited = ensure_inline_citations(text, source_units, evidence_spans)
    if strip_direct_answer_prefix and cited:
        cited = re.sub(r"^>\s*\*\*Câu trả lời trực tiếp:\*\*\s*", "", cited.strip(), flags=re.IGNORECASE).strip()
    return re.sub(r"[,;\s]*\[\s*$", "", cited).strip()


def run_cpu_extractive_fallback(
    cpu_engine: Any,
    state: dict[str, Any],
    *,
    model_family: str,
    context_coverage: dict[str, Any],
) -> dict[str, Any]:
    """Runs the deterministic CPU extractive engine as fallback while preserving coverage."""
    res = cpu_engine.run(state)
    res["generator_model_family"] = model_family
    res.setdefault("context_coverage", context_coverage)
    return res
