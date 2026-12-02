"""
GPU Finetune Mode - Agentic Summarizer Agent (7-Model SOTA Pipeline).
Implements the full Dual-QLoRA Generator -> Critic self-correction loop:
  - Generator QLoRA (03_agent3_summarizer/generator_qlora): Grounded synthesis with claim decomposition.
  - Critic QLoRA (03_agent3_summarizer/critic_qlora): Factuality evaluation with actionable feedback.
  - Executes up to max_internal_retry=2 self-correction rewrite passes when Critic signals issues.
  - Zero-Hallucination Out-of-Domain Guard protection.
"""

from __future__ import annotations

import re
from typing import Any

from agents.agent3_summarizer.components.critic import (
    build_verification_failed_state,
    evaluate_critic_contract,
)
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
from core.schemas import SummarizerCriticOutput, SummarizerGeneratorOutput
from core.state import AgentState, EvidenceSpan
from core.verifier import (
    find_best_supporting_unit,
    split_answer_into_atomic_claims,
)
from utils.llm_client import llm_client
from modes.cpu_min.summarizer import CPUMinSummarizerAgent


def _prioritize_units_for_query(query: str, source_units: list[Any]) -> list[Any]:
    """Rank source_units so chunks matching technical query terms appear first and Task/Point tables go last,
    while preserving natural page order for overview/preparation queries."""
    if not source_units:
        return source_units
    low_q = (query or "").lower()
    is_overview_q = any(
        k in low_q
        for k in (
            "nội dung cần nghiên cứu",
            "chuẩn bị",
            "mục tiêu",
            "tóm tắt",
            "tổng quan",
            "gồm những gì",
            "nội dung chính",
            "lộ trình",
        )
    )
    q_tokens = [
        t.lower() for t in re.findall(r"[A-Za-z0-9À-ỹ_]{3,}", query or "")
        if t.lower() not in {"tóm", "tắt", "tổng", "quan", "nội", "dung", "cấu", "hình", "các", "bước", "chỉ", "thị", "tài", "liệu", "nghiên", "cứu", "giải", "thích", "viết", "công", "thức", "chuẩn", "bị"}
    ]

    def _score(unit: Any) -> tuple[int, int, int]:
        txt = (unit.get("text") if isinstance(unit, dict) else getattr(unit, "text", "")) or ""
        low = txt.lower()
        page_no = int((unit.get("page_no") or unit.get("page") or 1) if isinstance(unit, dict) else 1)
        is_task_table = 1 if ("ước lượng" in low and "point" in low and ("tv1" in low or "tv2" in low)) else 0
        if is_overview_q:
            # Keep natural reading order (page 1 -> N) while pushing task/point tables to the end
            return (-is_task_table, 0, -page_no)
        hits = sum(1 for tok in q_tokens if tok in low)
        has_code_or_math = 1 if any(m in low for m in ("proxy_pass", "server_name", "upstream", "softmax", "attention(", "$$", "listen 80")) else 0
        return (-is_task_table, hits * 3 + has_code_or_math * 2, -page_no)

    return sorted(source_units, key=_score, reverse=True)


def _format_clean_context(units: list[Any], max_chars: int = 4800) -> str:
    """Format prioritized units cleanly as [1] (Trang X): ... with fair per-unit budget so all pages fit."""
    valid_units = [u for u in units if ((u.get("text") if isinstance(u, dict) else getattr(u, "text", "")) or "").strip()]
    if not valid_units:
        return ""
    per_unit_cap = max(700, (max_chars - 120 * len(valid_units)) // len(valid_units))
    parts = []
    total = 0
    for idx, u in enumerate(valid_units, 1):
        txt = (u.get("text") if isinstance(u, dict) else getattr(u, "text", "")) or ""
        txt = re.sub(r"[ \t]+\n", "\n", txt)
        txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
        if len(txt) > per_unit_cap:
            txt = txt[:per_unit_cap].rsplit(" ", 1)[0].strip() + "..."
        page = (u.get("page_no") or u.get("page") or 1) if isinstance(u, dict) else 1
        block = f"[{idx}] (Trang {page}):\n{txt}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def _needs_completeness_enrichment(query: str, answer: str, source_units: list[Any]) -> bool:
    """Only fall back to extractive synthesis if Qwen2.5-7B returned an empty/broken/non-Vietnamese answer."""
    ans = (answer or "").strip()
    q_low = (query or "").lower()
    is_short_q = any(
        k in q_low
        for k in ("chỉ nêu đáp án", "chỉ đáp án", "only the answer", "just the answer", "trả lời ngắn", "một câu", "1 câu")
    )
    if len(ans) < (15 if is_short_q else 100) and len(source_units) >= 3:
        return True
    if re.search(r"[à-ỹÀ-Ỹ]", query or "") and len(re.findall(r"[à-ỹÀ-Ỹ]", ans)) < (3 if is_short_q else 8):
        return True
    return False


_PROMPT_LEAK_REGEXES = (
    re.compile(r"[^\n]*(?:đọc hiểu ngữ cảnh\s*\(Context\)|trả lời câu hỏi\s*\(Question\)|chính xác,\s*khách quan\s*và\s*có căn cứ)[^\n]*\.?", re.IGNORECASE),
    re.compile(r"[^\n]*Nhiệm vụ của\s+[^\n]{1,60}\s+là\s+đọc hiểu[^\n]*\.?", re.IGNORECASE),
    re.compile(r"[^\n]*Nội dung phương pháp và kết quả chính tại trang\s*\d+[^\n]*", re.IGNORECASE),
    re.compile(r"[^\n]*(?:QUY TẮC BẮT BUỘC|GIỮ NGUYÊN tiếng Anh|GIỮ NGUYÊN toàn bộ công thức|CHỈ sử dụng định dạng JSON|Bản dịch tiếng Việt học thuật:|Academic RAG Summarizer|Các lập trình viên chuyên nghiệp|Yêu cầu trình bày:)[^\n]*", re.IGNORECASE),
)


def _has_prompt_leak(text: str) -> bool:
    """Detect whether generated prose contains leaked LoRA training prompt instructions."""
    if not text:
        return False
    return any(rx.search(text) for rx in _PROMPT_LEAK_REGEXES)


def _remove_orphaned_headings(text: str) -> str:
    """Drop trailing or empty markdown/numbered headings whose body was completely stripped."""
    lines = text.splitlines()
    heading_rx = re.compile(r"^\s*(?:#{1,4}\s+\S|\d+\.\s+\S|\*\*\d+\.\s+[^*]+\*\*\s*$)")
    kept: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if heading_rx.match(ln):
            j = i + 1
            has_body = False
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    j += 1
                    continue
                if heading_rx.match(lines[j]):
                    break
                has_body = True
                break
            if not has_body:
                i += 1
                continue
        kept.append(ln)
        i += 1
    return "\n".join(kept).strip()


def _sanitize_answer_prose(text: str) -> str:
    """Clean raw chunk/doc IDs and any leaked prompt instructions from generated prose."""
    if not text:
        return text

    def _clean_doc_id(m: re.Match) -> str:
        body = m.group(1)
        body = re.sub(r"_p\d+_c\d+$", "", body)
        return body.replace("_", " ").strip()

    cleaned = re.sub(r"\b(?:doc|gemini)_[a-f0-9]{6,12}_([A-Za-z0-9À-ỹ_.-]+)", _clean_doc_id, text)
    cleaned = re.sub(r"\b([A-Za-z0-9À-ỹ _.-]+?)_p\d+_c\d+\b", r"\1", cleaned)
    # Repair accidental newline splits inside decimal numbers (e.g. "43.\n\n5") or before years ("WMT\n\n2014")
    cleaned = re.sub(r"(\d+)\.\s*\n+\s*(\d+)\b", r"\1.\2", cleaned)
    cleaned = re.sub(r"\b(WMT|BLEU|EM|F1|ROUGE|GPT|BERT|T5|LLaMA)\s*\n+\s*(\d{4}|\d+(?:\.\d+)?)\b", r"\1 \2", cleaned)
    for rx in _PROMPT_LEAK_REGEXES:
        cleaned = rx.sub("", cleaned)

    leak_lines = (
        "Câu hỏi: Nội dung phương pháp và kết quả chính",
        "保留",
    )
    filtered_lines = [
        ln for ln in cleaned.splitlines()
        if not any(tok in ln for tok in leak_lines)
        and not re.match(r"^\s*\[?Unit ID\s*:", ln, re.I)
    ]
    res = "\n".join(filtered_lines).strip()
    res = re.sub(r"\[Unit ID:[^\]]*\]\s*:?", "", res, flags=re.I)
    # Strip any residual Chinese/CJK/Hangul characters or parenthesized pinyin
    res = re.sub(r"（[a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ\s\-]+）", "", res)
    res = re.sub(r"[\u4e00-\u9fff\u3002\u3000-\u303f\uac00-\ud7af]+", "", res)
    # Truncate any n-gram repetition loop (e.g. "BẮT BUỘC BẮT BUỘC BẮT BUỘC...")
    loop_m = re.search(r"(\b[\wÀ-ỹ]{2,}(?:\s+[\wÀ-ỹ]{2,}){0,3}\b)(?:\s+\1){3,}", res, re.IGNORECASE)
    if loop_m:
        cut_pos = loop_m.start()
        prefix = res[:cut_pos].rstrip()
        # Trim back to last complete line or sentence
        last_nl = prefix.rfind("\n")
        if last_nl > 80:
            prefix = prefix[:last_nl].rstrip()
        res = prefix
    res = re.sub(r"[ \t]{2,}", " ", res)
    res = re.sub(r"\n{3,}", "\n\n", res)
    res = _remove_orphaned_headings(res)
    return res.strip()


def _has_repetition_loop(text: str) -> bool:
    """Detect token/phrase repetition loops from LLM decoding."""
    if not text:
        return False
    return bool(re.search(r"(\b[\wÀ-ỹ]{2,}(?:\s+[\wÀ-ỹ]{2,}){0,3}\b)(?:\s+\1){3,}", text, re.IGNORECASE))


def _unwrap_pdf_lines(raw_txt: str) -> list[str]:
    """Rejoin mid-sentence PDF line wraps while preserving headings, bullets, and Key: Value items."""
    raw_lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
    merged: list[str] = []
    heading_rx = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-ZÀ-ỸĐ]|Mục tiêu|Nội dung cần nghiên cứu và chuẩn bị|Nội dung cần nghiên cứu|Khái niệm cơ bản)\b")
    kv_rx = re.compile(r"^[A-ZÀ-ỸĐa-z0-9_/().\s-]{2,42}:\s+\S")
    for ln in raw_lines:
        if re.match(r"^\d{4}-\d{2}-\d{2}$", ln) or re.match(r"^Trang\s+\d+\s*/\s*\d+$", ln, re.I):
            continue
        is_new_block = (
            ln.startswith(("•", "-", "*", "#"))
            or bool(heading_rx.match(ln))
            or bool(kv_rx.match(ln))
        )
        prev_is_heading = bool(merged and heading_rx.match(merged[-1]) and len(merged[-1]) < 95)
        if not merged or is_new_block or prev_is_heading or merged[-1].endswith((".", ":", "?", "!", ";")):
            merged.append(ln)
        else:
            merged[-1] = f"{merged[-1]} {ln}"
    return merged


def _synthesize_clean_structured_answer(query: str, units: list[Any]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a clean, multi-page, hierarchical Vietnamese Markdown synthesis directly from SourceUnits
    without prompt-leak, repetition loops, or technical mistranslation."""
    if not units:
        return "", [], []

    sections: list[str] = []
    spans: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    seen_pages: set[int] = set()
    seen_lines: set[str] = set()
    heading_rx = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-ZÀ-ỸĐ]|Mục tiêu|Nội dung cần nghiên cứu|Khái niệm cơ bản)$|^\d+(?:\.\d+)*\.?\s+[A-ZÀ-ỸĐ]")
    kv_rx = re.compile(r"^([A-ZÀ-ỸĐa-z0-9_/().\s-]{2,42}):\s+(.+)$")

    for idx, u in enumerate(units[:6], 1):
        if not isinstance(u, dict):
            continue
        raw_txt = str(u.get("text") or "").strip()
        if not raw_txt:
            continue
        p_no = int(u.get("page_no") or u.get("page") or 1)
        d_id = str(u.get("doc_id") or u.get("document_id") or "doc_1")

        if p_no not in seen_pages:
            seen_pages.add(p_no)
            spans.append(
                {
                    "id": f"ev_{len(spans)+1}",
                    "unit_id": u.get("id", f"u_{idx}"),
                    "doc_id": d_id,
                    "document_id": u.get("document_id") or d_id,
                    "filename": u.get("filename") or u.get("title") or "",
                    "page_no": p_no,
                    "quote": raw_txt[:320],
                    "context_hash": u.get("context_hash") or "",
                }
            )

        unit_lines: list[str] = []
        for s in _unwrap_pdf_lines(raw_txt):
            if len(s) < 4:
                continue
            norm_key = re.sub(r"\s+", " ", s.lower())
            if norm_key in seen_lines:
                continue
            seen_lines.add(norm_key)

            if heading_rx.match(s) and len(s) < 95:
                unit_lines.append(f"\n### {s}")
            elif s.startswith(("•", "-", "*")):
                clean_b = s.lstrip("•-* ").strip()
                unit_lines.append(f"- {clean_b}")
                if len(claims) < 12 and len(clean_b) > 20:
                    claims.append({"id": f"claim_{len(claims)+1}", "text": clean_b, "unit_id": u.get("id", f"u_{idx}")})
            elif kv_rx.match(s):
                m_kv = kv_rx.match(s)
                k_part, v_part = m_kv.group(1).strip(), m_kv.group(2).strip()
                unit_lines.append(f"- **{k_part}:** {v_part}")
                if len(claims) < 12 and len(s) > 25:
                    claims.append({"id": f"claim_{len(claims)+1}", "text": s, "unit_id": u.get("id", f"u_{idx}")})
            else:
                unit_lines.append(f"- {s}")
                if len(claims) < 12 and len(s) > 25:
                    claims.append({"id": f"claim_{len(claims)+1}", "text": s, "unit_id": u.get("id", f"u_{idx}")})

            if len(unit_lines) >= 14:
                break

        if unit_lines:
            unit_lines[-1] = f"{unit_lines[-1]} [{idx}]"
            sections.append("\n".join(unit_lines).strip())

    return "\n\n".join(sections).strip(), spans, claims


def _robust_repair_critic_dict(critic_dict: dict[str, Any]) -> dict[str, Any]:
    """Repairs malformed JSON/YAML responses from remote Critic QLoRA so valid 'accept' is never lost."""
    if not isinstance(critic_dict, dict):
        return {"action": "rewrite", "critique": str(critic_dict), "issues_found": ["malformed_critic_dict"]}

    critique_str = str(critic_dict.get("critique") or "")
    prefix = "Không thể phân tích phản hồi JSON từ Critic:"
    if prefix in critique_str or critic_dict.get("issues_found") == ["critic_malformed_json_response"]:
        raw = critique_str.split(prefix, 1)[1].strip() if prefix in critique_str else critique_str

        # 1. Try AST literal eval for Python dict string with single quotes
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            block = m.group(0)
            try:
                import ast
                parsed = ast.literal_eval(block)
                if isinstance(parsed, dict) and "action" in parsed:
                    critic_dict["action"] = str(parsed["action"]).lower()
                    critic_dict["critique"] = str(parsed.get("critique", raw[:300]))
                    critic_dict["issues_found"] = parsed.get("issues_found", [])
                    return critic_dict
            except Exception:
                pass

        # 2. Robust Regex for action key
        action_match = re.search(
            r"['\"]?action['\"]?\s*[:=]\s*['\"]?(accept|approve|rewrite|request_more_context)['\"]?",
            raw,
            re.IGNORECASE,
        )
        if action_match:
            val = action_match.group(1).lower()
            act = "accept" if val in ("accept", "approve") else ("request_more_context" if val == "request_more_context" else "rewrite")
            critic_dict["action"] = act
            crit_match = re.search(r"['\"]?critique['\"]?\s*[:=]\s*(.*?)(?=['\"]?action|\Z)", raw, re.DOTALL | re.IGNORECASE)
            if crit_match:
                critic_dict["critique"] = crit_match.group(1).strip(" \t\n\r'\",")
            critic_dict["issues_found"] = []

    return critic_dict


class GPUFinetuneSummarizerAgent(BaseAgent):
    """Summarizer Agent executing Fine-Tuned Generator + Critic Dual-QLoRA loop."""

    def __init__(self, max_internal_retry: int = 0):
        super().__init__(name="GPUFinetuneSummarizerAgent", max_internal_retry=max_internal_retry)
        self.cpu_engine = CPUMinSummarizerAgent()

    def run(self, state: AgentState) -> dict[str, Any]:
        proc_status = str(state.get("processing_status") or "")
        if proc_status in ("RETRIEVAL_FAILED", "EXTRACTION_FAILED"):
            err_msg = state.get("error_message") or f"Quá trình xử lý thất bại ở tầng trước ({proc_status})."
            self.logger.error(f"[GPU Finetune Summarizer] Bỏ qua tóm tắt do lỗi tầng trước: {proc_status}")
            trace = self.log_action("gpu_finetune_summarizer_aborted", {"status": proc_status, "error": err_msg})
            return {
                "answer": err_msg,
                "final_report": err_msg,
                "processing_status": proc_status,
                "error_stage": state.get("error_stage") or "summarizer",
                "error_code": proc_status,
                "error_message": err_msg,
                "confidence": "low",
                "reasoning_trace": [trace],
            }

        query = state.get("query") or state.get("question", "")
        source_units = state.get("source_units", []) or []

        # Early exit if prior stage (e.g. Retrieval Out-of-Bounds) already formulated an authoritative answer
        if state.get("answer_status") == "NOT_FOUND_IN_DOCUMENT" and state.get("answer"):
            trace = self.log_action("gpu_finetune_summarizer_preserved_not_found", {"reason": str(state.get("answer"))[:100]})
            return {
                "answer": state["answer"],
                "final_report": state.get("final_report") or state["answer"],
                "claims": [],
                "evidence_spans": [],
                "critic_action": "approve",
                "processing_status": "SUCCESS",
                "answer_status": "NOT_FOUND_IN_DOCUMENT",
                "evidence_status": "NOT_FOUND",
                "reasoning_trace": [trace],
            }

        self.logger.info(
            f"[GPU Finetune Summarizer] Running Dual-QLoRA Generator -> Critic loop for: '{query[:65]}' "
            f"({len(source_units)} units)"
        )

        clean_q = query.strip()
        primary_intent = str(state.get("primary_intent") or "")
        # In MIXED_QA, the query purposefully compares target document concepts with external techniques.
        # Zero-Hallucination Guard should allow the synthesis rather than false-alarming on the outside concepts!
        if primary_intent != "MIXED_QA":
            ood_res = run_out_of_domain_guard(
                clean_q,
                source_units,
                model_family="gpu_finetune_guard",
                trace_fn=lambda reason: self.log_action("gpu_finetune_summarization_completed", {"status": "out_of_domain", "reason": reason}),
            )
            if ood_res is not None:
                self.logger.info("[GPU Finetune Summarizer] Zero-Hallucination Guard triggered.")
                return ood_res

        prioritized_units = _prioritize_units_for_query(clean_q, source_units)
        _, _, context_coverage = pack_context_with_coverage(prioritized_units, max_tokens=2600)
        context_str = _format_clean_context(prioritized_units, max_chars=4800)

        current_answer = ""
        current_claims: list[Any] = []
        current_spans_raw: list[dict[str, Any]] = []
        internal_attempts = 0
        last_critic_feedback = ""
        critic_action = "approve"
        critique_text = ""
        critic_out = None
        last_gen_usage: dict[str, Any] = {}
        is_vi_query = bool(re.search(r"[à-ỹÀ-Ỹ]", clean_q))

        while internal_attempts <= self.max_internal_retry:
            internal_attempts += 1

            # 1. Generator Pass: Gemini-grade synthesis via Kaggle Qwen2.5-7B (100% Kaggle, 0% Gemini API)
            from utils.language import detect_explicit_answer_language, detect_language

            q_low = clean_q.lower()
            target_lang = detect_explicit_answer_language(clean_q) or detect_language(clean_q, default="vi")
            is_vi_target = target_lang == "vi"

            is_config_q = any(k in q_low for k in ("nginx", "proxy", "upstream", "server_name", "cấu hình", "docker"))
            is_math_q = any(k in q_low for k in ("công thức", "attention", "transformer", "encoder", "decoder", "phương trình", "toán", "formula", "equation"))
            is_answer_only = any(
                k in q_low
                for k in ("chỉ đáp án", "chỉ nêu", "only the answer", "just the answer", "trả lời ngắn", "một câu", "1 câu")
            )
            is_comparison_q = any(k in q_low for k in ("so sánh", "khác nhau", "giống nhau", "compare", "difference", " vs ", "versus"))
            is_procedure_q = any(k in q_low for k in ("các bước", "quy trình", "liệt kê", "hướng dẫn", "steps", "how to", "list "))
            is_broad_q = any(
                k in q_low
                for k in ("tóm tắt", "tổng quan", "kết luận", "đóng góp", "nội dung chính", "báo cáo", "summarize", "overview", "/tom-tat")
            )

            lang_rule = (
                "- Trả lời tự nhiên, mạch lạc bằng TIẾNG VIỆT học thuật chuẩn xác dựa hoàn toàn trên Tài liệu nguồn (tuyệt đối không dùng tiếng Trung, không lặp lại chỉ dẫn hệ thống)."
                if is_vi_target
                else "- Answer naturally and accurately in fluent ACADEMIC ENGLISH grounded strictly in the source text (do not repeat system instructions)."
            )
            format_rules = [
                lang_rule,
                "- Giữ nguyên thuật ngữ chuyên ngành tiếng Anh, tên chỉ thị và ký hiệu toán học."
                if is_vi_target
                else "- Preserve technical terms, directives, and mathematical notation accurately.",
                "- Gắn trích dẫn [1], [2] ở cuối câu/đoạn theo đúng số đoạn nguồn."
                if is_vi_target
                else "- Attach inline citations [1], [2] matching the numbered source passages.",
            ]

            if is_answer_only:
                format_rules.append(
                    "- CHỈ ĐƯA ĐÁP ÁN TRỰC TIẾP trong 1–2 câu ngắn gọn, súc tích, không mở bài dài dòng, không chia mục."
                    if is_vi_target
                    else "- Provide ONLY the direct answer in 1–2 concise sentences with no preamble or section headings."
                )
                gen_max_tokens = 160
            elif is_comparison_q:
                format_rules.append(
                    "- Trình bày bảng đối chiếu Markdown rõ ràng theo từng tiêu chí, kèm 1–2 câu kết luận ngắn."
                    if is_vi_target
                    else "- Present a clear Markdown comparison table across criteria, followed by a brief 1–2 sentence conclusion."
                )
                gen_max_tokens = 420
            elif is_procedure_q:
                format_rules.append(
                    "- Trình bày theo các bước/mục đánh số (1., 2., 3., ...) rõ ràng."
                    if is_vi_target
                    else "- Present as a clear numbered list (1., 2., 3., ...)."
                )
                gen_max_tokens = 360
            elif is_broad_q:
                format_rules.append(
                    "- Tổng hợp có cấu trúc rõ ràng (Mục tiêu → Phương pháp/Kiến trúc → Kết quả chính → Hạn chế) nhưng cô đọng, không chép nguyên văn đoạn dài."
                    if is_vi_target
                    else "- Synthesize cleanly (Objective → Method/Architecture → Key Results → Limitations) concisely without verbatim copying."
                )
                gen_max_tokens = 420
            else:
                format_rules.append(
                    "- Trả lời trực diện, tự nhiên như đang trao đổi chuyên môn (viết đoạn văn mạch lạc hoặc gạch ý ngắn nếu cần, không gò bó vào khuôn mẫu đánh số cứng nhắc)."
                    if is_vi_target
                    else "- Answer directly and naturally in clear prose (use short bullets only if helpful, avoid rigid boilerplate headings)."
                )
                gen_max_tokens = 360 if (is_config_q or is_math_q) else 280

            if is_config_q:
                format_rules.append("- Đặt các khối cấu hình kỹ thuật trong code block chuẩn (```nginx ... ```) và giữ nguyên tên tham số (weight, max_fails, fail_timeout, server, listen, server_name, proxy_pass, proxy_set_header).")
            if is_math_q:
                format_rules.append("- Viết đầy đủ công thức toán học bằng LaTeX chuẩn (`$$...$$` cho công thức khối, `$...$` cho ký hiệu) và giải thích rõ ý nghĩa từng thành phần.")

            gen_system = (
                "Bạn là Trợ lý AI Nghiên cứu Khoa học Cấp cao. "
                "Hãy trả lời chính xác, tự nhiên và đúng trọng tâm câu hỏi dựa hoàn toàn trên Tài liệu nguồn."
                if is_vi_target
                else "You are a Senior Academic Research AI Assistant. Answer accurately, naturally, and directly based strictly on the provided source text."
            )
            start_cue = (
                "Bắt đầu câu trả lời bằng tiếng Việt ngay dưới đây (không lặp lại đề bài):"
                if is_vi_target
                else "Begin your English answer directly below (do not repeat the prompt):"
            )
            gen_prompt = (
                f"Tài liệu nguồn:\n{context_str}\n\n"
                f"Câu hỏi: {clean_q}\n\n"
                "Yêu cầu trình bày:\n" + "\n".join(format_rules)
                + f"\n\n{start_cue}"
            )
            if last_critic_feedback:
                gen_prompt += f"\n\nGóp ý cần sửa: {last_critic_feedback}"

            generator_failed = False
            try:
                raw_gen = llm_client._call_remote_kaggle(
                    task="generate",
                    payload={
                        "prompt": gen_prompt,
                        "system_instruction": gen_system,
                        "temperature": 0.2,
                        "repetition_penalty": 1.15,
                        "max_tokens": gen_max_tokens,
                        "json_mode": False,
                        "adapter": "Qwen/Qwen2.5-7B-Instruct-AWQ",
                    },
                )
                gen_dict = {"answer": str(raw_gen or "").strip(), "claims": [], "evidence_spans": []}
                gen_out = SummarizerGeneratorOutput.from_dict(gen_dict, default_query=clean_q)
                had_leak = _has_prompt_leak(gen_out.answer)
                had_loop = _has_repetition_loop(gen_out.answer)
                current_answer = _sanitize_answer_prose(gen_out.answer)
                if had_leak or had_loop:
                    self.logger.warning(
                        f"[GPU Finetune Summarizer] Detected generator defect (leak={had_leak}, loop={had_loop}); "
                        "switching to clean multi-page structured synthesis."
                    )
                    syn_ans, syn_spans, syn_claims = _synthesize_clean_structured_answer(clean_q, prioritized_units)
                    if syn_ans:
                        current_answer = syn_ans
                        current_spans_raw = syn_spans
                        current_claims = syn_claims
                else:
                    current_claims = gen_out.claims
                    current_spans_raw = gen_out.evidence_spans

                # Fallback to extractive synthesis only if fine-tuned generator returned almost no Vietnamese when Vietnamese was requested
                if is_vi_target and len(re.findall(r"[à-ỹÀ-Ỹ]", current_answer)) < 6 and "$$" not in current_answer:
                    self.logger.warning("[GPU Finetune Summarizer] Generator returned non-Vietnamese answer; using extractive fallback.")
                    fb_ans, fb_spans, fb_cl = generate_summary_and_claims(clean_q, prioritized_units, force_extractive=True)
                    if len(re.findall(r"[à-ỹÀ-Ỹ]", fb_ans)) >= 15:
                        current_answer = fb_ans
                        if fb_spans:
                            current_spans_raw = fb_spans
                        if fb_cl:
                            current_claims = fb_cl
            except Exception as e:
                self.logger.warning(f"[GPU Finetune Summarizer] Remote generator fallback to local: {e}")
                generator_failed = True
                current_answer, fb_spans, fb_cl = generate_summary_and_claims(clean_q, source_units, force_extractive=True)
                current_spans_raw = fb_spans
                current_claims = fb_cl or split_answer_into_atomic_claims(current_answer, source_units)

            if not current_claims and not any(k in current_answer.lower() for k in ["không chứa nội dung", "không có thông tin", "không được đề cập"]):
                current_claims = split_answer_into_atomic_claims(current_answer, source_units)

            # 2. Critic Pass (Fail-Closed via shared evaluate_critic_contract)
            if not generator_failed:
                critic_exc: Exception | None = None
                critic_dict: dict[str, Any] | None = None
                try:
                    critic_claims = [c.get("text") or c.get("claim_text") or str(c) if isinstance(c, dict) else str(c) for c in current_claims]
                    critic_dict = llm_client.call_kaggle_specialist(
                        endpoint="api/summarize/critic",
                        payload={
                            "query": clean_q,
                            "answer": current_answer,
                            "context": context_str,
                            "claims": critic_claims,
                            "adapter": "critic",
                            "max_tokens": 96,
                        },
                        fallback_prompt=f"Context:\n{context_str}\n\nQuestion: {clean_q}\nAnswer:\n{current_answer}\nClaims: {critic_claims}",
                        fallback_system="",
                        adapter="critic",
                        timeout=float(self.settings.REMOTE_TIMEOUT_SECONDS or 90.0),
                    )
                    if isinstance(critic_dict, dict):
                        if isinstance(critic_dict.get("usage"), dict):
                            cu = critic_dict["usage"]
                            self.logger.info(
                                f"[GPU Finetune Critic] engine={cu.get('engine')} "
                                f"tokens={cu.get('completion_tokens')} latency={cu.get('latency_sec')}s "
                                f"speed={cu.get('tok_per_sec')} tok/s"
                            )
                        critic_dict = _robust_repair_critic_dict(critic_dict)
                except Exception as exc:
                    critic_exc = exc

                norm_claims = [
                    c if isinstance(c, dict) else {"id": f"claim_{i+1}", "text": str(c)}
                    for i, c in enumerate(current_claims)
                ]
                critic_res = evaluate_critic_contract(
                    current_answer,
                    norm_claims,
                    current_spans_raw,
                    precomputed_critic_data=critic_dict,
                    critic_exception=critic_exc,
                )
                if critic_res["processing_status"] == "VERIFICATION_FAILED":
                    fail_trace = self.log_action(
                        "gpu_finetune_critic_verification_failed",
                        {"error": critic_res["error_message"]},
                    )
                    return build_verification_failed_state(
                        answer=current_answer,
                        reason=critic_res["error_message"] or "GPU Finetune Critic failed",
                        context_coverage=context_coverage,
                        model_family="gpu_finetune_dual_qlora",
                        trace=fail_trace,
                    )

                critic_out = SummarizerCriticOutput.from_dict(critic_res["critic_feedback"])
                critic_action = critic_res["critic_action"]
                critique_text = critic_res["critic_feedback"].get("critique_rationale", "")

                critic_severity = str((critic_dict or {}).get("severity") or "").lower()
                if critic_action == "approve" or critic_severity in ("none", "minor"):
                    self.logger.info(f"[GPU Finetune Critic] PASS (action={critic_action}, severity={critic_severity or 'none'}) on attempt {internal_attempts}")
                    break
                elif critic_action in ("rewrite", "request_more_context") and internal_attempts <= self.max_internal_retry:
                    last_critic_feedback = f"Critique: {critique_text}. Issues: {getattr(critic_out, 'issues_found', [])}"
                    self.logger.info(f"[GPU Finetune Critic] REWRITE requested (severity={critic_severity or 'major'}: {critique_text}) -> Looping pass {internal_attempts + 1}")
                    continue
                else:
                    break
            else:
                # Generator fell back to local synthesis -> run fail-closed local critic contract
                norm_claims = [
                    c if isinstance(c, dict) else {"id": f"claim_{i+1}", "text": str(c)}
                    for i, c in enumerate(current_claims)
                ]
                failed_state, critic_res = run_fail_closed_critic_gate(
                    current_answer,
                    norm_claims,
                    current_spans_raw,
                    context_coverage=context_coverage,
                    model_family="gpu_finetune_dual_qlora",
                    trace_fn=lambda err: self.log_action("gpu_finetune_local_critic_failed", {"error": err}),
                )
                if failed_state is not None:
                    return failed_state
                current_claims = critic_res["claims"]
                critic_action = critic_res["critic_action"]
                critique_text = critic_res["critic_feedback"].get("critique_rationale", "")
                break

        # Enrich overly short, garbled, or incomplete Generator answers using multi-page extractive synthesis
        if current_answer and _needs_completeness_enrichment(clean_q, current_answer, prioritized_units):
            try:
                ext_ans, ext_spans, ext_cl = generate_summary_and_claims(clean_q, prioritized_units, force_extractive=True)
                if ext_ans and len(ext_ans.strip()) >= 120:
                    self.logger.info(
                        f"[GPU Finetune Summarizer] Enriching incomplete/garbled Generator answer ({len(current_answer)} chars) "
                        f"with multi-page synthesis ({len(ext_ans)} chars)."
                    )
                    current_answer = ext_ans
                    if ext_spans:
                        current_spans_raw = ext_spans
                    if ext_cl:
                        current_claims = ext_cl
            except Exception as enrich_exc:
                self.logger.warning(f"[GPU Finetune Summarizer] Multi-page enrichment skipped: {enrich_exc}")

        # Fallback to CPU engine if generation was completely empty
        if not current_answer or len(current_answer.strip()) < 50:
            self.logger.warning("[GPU Finetune Summarizer] Output insufficient, running CPU Engine fallback.")
            return run_cpu_extractive_fallback(
                self.cpu_engine,
                state,
                model_family="gpu_finetune_cpu_fallback",
                context_coverage=context_coverage,
            )

        # Clean raw chunk/doc IDs and ensure inline citations
        current_answer = _sanitize_answer_prose(current_answer)
        if not current_spans_raw and prioritized_units:
            seen_span_keys: set[tuple[str, int]] = set()
            for idx, u in enumerate(prioritized_units):
                if not isinstance(u, dict) or not str(u.get("text") or "").strip():
                    continue
                d_id = str(u.get("doc_id") or u.get("document_id") or "doc_1")
                p_no = int(u.get("page_no") or u.get("page") or 1)
                if (d_id, p_no) in seen_span_keys and len(seen_span_keys) < len(prioritized_units):
                    continue
                seen_span_keys.add((d_id, p_no))
                current_spans_raw.append(
                    {
                        "id": f"ev_{len(current_spans_raw)+1}",
                        "unit_id": u.get("id", f"u_{idx+1}"),
                        "doc_id": d_id,
                        "document_id": u.get("document_id") or d_id,
                        "filename": u.get("filename") or u.get("title") or "",
                        "page_no": p_no,
                        "quote": str(u.get("text") or "")[:1500].strip(),
                        "context_hash": u.get("context_hash") or "",
                    }
                )
                if len(current_spans_raw) >= 6:
                    break
        cited_answer = finalize_summarizer_answer(current_answer, prioritized_units, current_spans_raw)
        refined_spans = current_spans_raw

        trace = self.log_action(
            "gpu_finetune_summarization_completed",
            {
                "attempts": internal_attempts,
                "critic_action": critic_action,
                "critique": critique_text,
                "claims_count": len(current_claims),
                "usage": last_gen_usage,
            },
        )

        return {
            "answer": cited_answer,
            "claims": current_claims,
            "evidence_spans": [s.to_dict() if hasattr(s, "to_dict") else s for s in refined_spans],
            "critic_action": critic_action,
            "critic_feedback": {
                "action": critic_action,
                "critique": critique_text,
                "missing_key_points": getattr(critic_out, "missing_key_points", []) if critic_out and hasattr(critic_out, "missing_key_points") else [],
                "unsupported_claims": getattr(critic_out, "unsupported_claims", []) if critic_out and hasattr(critic_out, "unsupported_claims") else [],
            },
            "processing_status": "SUCCESS",
            "context_coverage": context_coverage,
            "generator_model_family": "gpu_finetune_dual_qlora",
            "reasoning_trace": [trace],
        }
