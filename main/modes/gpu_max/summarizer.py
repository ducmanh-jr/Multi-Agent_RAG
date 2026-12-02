"""
GPU Max Mode - Agentic 32B Reasoning Summarizer Agent (L3-L4 on Dual Tesla T4 TP=2).
Deploys Qwen/Qwen3-32B-AWQ (or QwQ-32B-AWQ) with /think Chain-of-Thought reasoning:
  - Streams <think>...</think> reasoning steps into thinking_trace & reasoning_trace for UI display.
  - Synthesizes deeply reasoned answers with [1], [2] citations and self-critique.
"""

from __future__ import annotations

import re
from typing import Any

from agents.agent3_summarizer.components.generator import (
    generate_summary_and_claims,
    pack_context_with_coverage,
)
from agents.agent3_summarizer.core import (
    finalize_summarizer_answer,
    run_cpu_extractive_fallback,
    run_fail_closed_critic_gate,
    run_out_of_domain_guard,
)
from core.base_agent import BaseAgent
from core.schemas import SummarizerCriticOutput
from core.state import AgentState, AtomicClaim, EvidenceSpan
from core.verifier import (
    evaluate_inner_critic_fast,
    find_best_supporting_unit,
    split_answer_into_atomic_claims,
)
from utils.llm_client import llm_client
from modes.cpu_min.summarizer import CPUMinSummarizerAgent


class GPUMaxSummarizerAgent(BaseAgent):
    """Summarizer Agent powered by Kaggle 32B AWQ Reasoning Model (Qwen3-32B-AWQ / QwQ-32B-AWQ) on Dual T4."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUMaxSummarizerAgent", max_internal_retry=max_internal_retry)
        self.cpu_engine = CPUMinSummarizerAgent()

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        source_units = state.get("source_units", []) or []
        required_entities = state.get("required_entities", []) or []

        clean_q = query.strip()
        ood_res = run_out_of_domain_guard(
            clean_q,
            source_units,
            model_family="qwen3_32b_awq",
            thinking_trace="<think>Phát hiện câu hỏi nằm ngoài phạm vi tài liệu ({ood_reason}). Kích hoạt phản hồi Zero-Hallucination Honest Refusal.</think>",
            trace_fn=lambda reason: self.log_action("gpu_max_summarization_completed", {"status": "out_of_domain", "reason": reason}),
        )
        if ood_res is not None:
            self.logger.info("[GPU Max Summarizer] Zero-Hallucination Guard triggered.")
            return ood_res

        self.logger.info(f"[GPU Max Summarizer] 32B /think CoT reasoning on Dual T4 for: '{query[:65]}'")

        context_str, _, context_coverage = pack_context_with_coverage(source_units, max_tokens=6000)

        prompt = f"""Bạn là Đại Mô Hình Suy Luận Nghiên Cứu Khoa Học 32B (Qwen3-32B-AWQ / QwQ-32B-AWQ chạy Tensor Parallelism TP=2 trên Kaggle Dual Tesla T4).
Hãy suy luận từng bước (Chain-of-Thought ngắn gọn dưới 600 từ trong thẻ <think>...</think>), đối chiếu chéo các đoạn tài liệu và số liệu, sau đó xuất kết quả JSON chuẩn xác:

Tài liệu nguồn:
{context_str}

Câu hỏi nghiên cứu: "{query}"

YÊU CẦU TRẢ VỀ ĐÚNG ĐỊNH DẠNG JSON:
{{
  "answer": "Câu trả lời học thuật chuyên sâu, có gắn trích dẫn [1], [2] tương ứng tài liệu nguồn...",
  "evidence_spans": [
    "Câu trích dẫn nguyên văn từ tài liệu..."
  ],
  "claims": [
    {{"text": "Mệnh đề nguyên tử độc lập", "unit_id": "Unit ID"}}
  ],
  "is_supported": true,
  "missing_key_points": [],
  "critic_action": "approve"
}}"""

        answer = ""
        thinking_trace = ""
        raw_claims: list[Any] = []
        raw_spans: list[Any] = []
        critic_out = SummarizerCriticOutput()
        res_32b: dict[str, Any] = {}

        if self.settings.REMOTE_INFERENCE_URL:
            try:
                res_32b = llm_client.call_gpu_max_32b(
                    prompt=prompt,
                    enable_thinking=True,
                    temperature=0.2,
                    max_tokens=2560,
                    json_mode=True,
                )
            except Exception as e:
                self.logger.warning(f"[GPU Max Summarizer] Remote 32B GPU connection error: {e}")
                res_32b = {}

            if res_32b:
                thinking_trace = str(res_32b.get("thinking") or "")
                parsed = res_32b.get("parsed")
                ans_candidate = (
                    str(parsed.get("answer") or "").strip()
                    if isinstance(parsed, dict)
                    else ""
                )
                failed_state, critic_res = run_fail_closed_critic_gate(
                    ans_candidate,
                    list(parsed.get("claims") or []) if isinstance(parsed, dict) else [],
                    list(parsed.get("evidence_spans") or []) if isinstance(parsed, dict) else [],
                    context_coverage=context_coverage,
                    model_family="qwen3_32b_awq",
                    precomputed_critic_data=parsed if (isinstance(parsed, dict) and ans_candidate) else {"error": "invalid_32b_schema"},
                    trace_fn=lambda reason: self.log_action("gpu_max_critic_schema_invalid", {"error": reason}),
                    fallback_answer=ans_candidate or str(res_32b.get("text") or ""),
                )
                if failed_state is not None:
                    self.logger.error(f"[GPU Max Summarizer] {failed_state.get('error_message')}")
                    return failed_state

                from agents.agent3_summarizer.components.prose_style import sanitize_answer_prose

                answer = sanitize_answer_prose(ans_candidate)
                raw_spans = parsed.get("evidence_spans", []) or []
                raw_claims = parsed.get("claims", []) or []
                critic_out = SummarizerCriticOutput.from_dict(critic_res["critic_feedback"])

        is_remote_failed = bool(res_32b.get("is_fallback") or not answer or len(answer.strip()) < 50)
        if is_remote_failed:
            self.logger.warning("[GPU Max Summarizer] Remote 32B GPU offline/timeout, falling back to High-Precision CPU Engine.")
            return run_cpu_extractive_fallback(
                self.cpu_engine,
                state,
                model_family="gpu_max_cpu_fallback",
                context_coverage=context_coverage,
            )

        evidence_spans: list[dict[str, Any]] = []
        for idx, sp in enumerate(raw_spans[:6]):
            q_str = sp.get("quote", "") if isinstance(sp, dict) else str(sp)
            if not q_str.strip():
                continue
            best_u = find_best_supporting_unit(q_str, source_units)
            evidence_spans.append(
                EvidenceSpan(
                    id=f"ev_{idx + 1}",
                    quote=q_str,
                    unit_id=best_u.get("id", "u1") if best_u else "u1",
                    doc_id=best_u.get("doc_id", "doc") if best_u else "doc",
                    page_no=best_u.get("page_no", 1) if best_u else 1,
                ).to_dict()
            )

        claims = split_answer_into_atomic_claims(answer, source_units, existing_claims=raw_claims)
        answer = finalize_summarizer_answer(answer, source_units, evidence_spans)

        trace = self.log_action(
            "gpu_max_summarization_completed",
            {
                "model": "Qwen3-32B-AWQ (TP=2 Dual T4)",
                "thinking_tokens_chars": len(thinking_trace),
                "thinking_preview": thinking_trace[:400] if thinking_trace else "",
                "critic_action": critic_out.action,
                "claims_count": len(claims),
            },
        )

        return {
            "answer": answer,
            "claims": claims,
            "evidence_spans": evidence_spans,
            "thinking_trace": thinking_trace,
            "critic_action": critic_out.action,
            "critic_feedback": critic_out.to_dict(),
            "processing_status": "SUCCESS",
            "context_coverage": context_coverage,
            "generator_model_family": "qwen3_32b_awq",
            "reasoning_trace": [trace],
        }


