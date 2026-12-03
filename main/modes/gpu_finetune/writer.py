"""
GPU Finetune Mode - Agentic Writer Agent (7-Model SOTA Pipeline).
Leverages Remote GPU Worker powered by:
  - Fine-Tuned Qwen2.5-7B DoRA + rsLoRA (05_agent5_writer):
    Trained to Loss = 0.0149 and Token Accuracy = 99.6%.
    Synthesizes publication-grade scientific academic reports with strict evidence attribution,
    formal scholarly prose, and structured sections.
"""

from __future__ import annotations

import re
from typing import Any
from core.base_agent import BaseAgent
from core.state import AgentState
from agents.agent5_writer.node import compile_academic_report_payload
from utils.llm_client import llm_client


WRITER_TRAINING_SYSTEM_PROMPT = (
    "Bạn là một Chuyên gia Viết Báo cáo Nghiên cứu Khoa học và Học thuật Xuất sắc. "
    "Nhiệm vụ của bạn là tổng hợp các phát hiện, mệnh đề khoa học đã kiểm chứng và ngữ cảnh thành một Báo cáo Khoa học hoàn chỉnh, chuyên sâu, học thuật. "
    "Hãy trình bày toàn bộ báo cáo (từ tiêu đề, các đề mục, nội dung phân tích, cho đến phần kết luận) bằng TIẾNG VIỆT học thuật chuẩn mực, ngay cả khi tài liệu nguồn là tiếng Anh. "
    "Giữ nguyên các thuật ngữ kỹ thuật quốc tế trong ngoặc đơn nếu cần (ví dụ: Multi-Head Attention, Scaled Dot-Product, Positional Encoding, Self-Attention). "
    "Bảo toàn nguyên vẹn các công thức toán học LaTeX (`$$...$$`, `$...$`), bảng Markdown và khối mã lệnh (code blocks) từ bằng chứng đã xác minh."
)


class GPUFinetuneWriterAgent(BaseAgent):
    """Writer Agent powered by Fine-Tuned Qwen2.5-7B DoRA + rsLoRA (Accuracy: 99.6%)."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUFinetuneWriterAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        verified_claims = state.get("verified_claims", []) or []
        rejected_claims = state.get("rejected_claims", []) or []
        retrieved_docs = state.get("retrieved_docs", []) or []
        answer = state.get("answer", "")
        evidence_spans = [s if isinstance(s, dict) else {"quote": str(s), "doc_id": "doc_1", "page_no": 1} for s in (state.get("evidence_spans", []) or [])]
        retrieved_docs = [d if isinstance(d, dict) else {"text": str(d), "preview": str(d), "title": "Tài liệu", "doc_id": "doc_1", "page_no": 1} for d in (state.get("retrieved_docs", []) or [])]

        self.logger.info(f"[GPU Finetune Writer] Formatting academic report via DoRA Model for query: '{query[:65]}'")

        # Ensure claims are normalized dicts
        norm_v_claims: list[dict[str, Any]] = []
        for c in verified_claims:
            if isinstance(c, dict):
                norm_v_claims.append(c)
            elif hasattr(c, "to_dict"):
                norm_v_claims.append(c.to_dict())
            else:
                norm_v_claims.append({"claim": str(c), "claim_text": str(c), "text": str(c), "status": "SUPPORT"})
        verified_claims = norm_v_claims

        norm_r_claims: list[dict[str, Any]] = []
        for c in rejected_claims:
            if isinstance(c, dict):
                norm_r_claims.append(c)
            elif hasattr(c, "to_dict"):
                norm_r_claims.append(c.to_dict())
            else:
                norm_r_claims.append({"claim": str(c), "claim_text": str(c), "text": str(c), "status": "CONTRADICT"})
        rejected_claims = norm_r_claims

        evidence_status = str(state.get("evidence_status") or "")
        answer_status = str(state.get("answer_status") or "")
        is_out_of_domain = bool(state.get("is_out_of_domain", False))
        primary_intent = str(state.get("primary_intent") or "")
        is_refusal = (
            primary_intent != "MIXED_QA"
            and (
                is_out_of_domain
                or answer_status == "NOT_FOUND_IN_DOCUMENT"
                or any(kw in str(answer).lower() for kw in ["hoàn toàn không được đề cập", "không được đề cập", "chưa xuất hiện trong tài liệu", "không tìm thấy"])
                or (evidence_status == "NOT_FOUND" and not verified_claims)
            )
        )

        # Honest Refusal Fast-Path: If no evidence was found in the target document,
        # produce an authoritative, concise, academic refusal immediately without wasting 2048 tokens or hanging remote API!
        if is_refusal:
            if state.get("final_report") and "OUT_OF_BOUNDS_PAGE" in str(state["final_report"]):
                refusal_report = state["final_report"]
            else:
                specific_reason = str(state.get("answer") or "")
                if "không tồn tại trang" in specific_reason.lower() or "chỉ có" in specific_reason.lower() or "ngoài phạm vi" in specific_reason.lower():
                    refusal_report = (
                        f"# Báo cáo Thẩm định Học thuật (Academic Audit Report)\n\n"
                        f"> **Trạng thái Thẩm định:** [`OUT_OF_BOUNDS_PAGE` | `HONEST_REFUSAL`]\n\n"
                        f"### 1. Tóm tắt Kết luận\n"
                        f"{specific_reason}\n\n"
                        f"### 2. Chi tiết Thẩm định\n"
                        f"- **Yêu cầu đối chiếu:** *\"{query}\"*\n"
                        f"- **Kết luận xác minh:** Số trang yêu cầu nằm ngoài phạm vi số trang thực tế của tài liệu mục tiêu. "
                        f"Hệ thống từ chối tạo sinh nội dung suy đoán để tuân thủ nghiêm ngặt chính sách bảo vệ trung thực học thuật (Zero-Hallucination Policy).\n"
                    )
                else:
                    refusal_report = (
                        f"# Báo cáo Thẩm định Học thuật (Academic Audit Report)\n\n"
                        f"> **Trạng thái Thẩm định:** [`NOT_FOUND_IN_DOCUMENT` | `HONEST_REFUSAL`]\n\n"
                        f"### 1. Tóm tắt Kết luận\n"
                        f"Dựa trên việc rà soát và đối chiếu toàn diện tài liệu mục tiêu, hệ thống xác nhận **không tìm thấy** "
                        f"bất kỳ thông tin hoặc bằng chứng thực nghiệm nào liên quan đến yêu cầu: *\"{query}\"*.\n\n"
                        f"### 2. Chi tiết Thẩm định\n"
                        f"- **Mệnh đề kiểm tra:** Không có cơ sở đối chiếu trong tài liệu mục tiêu.\n"
                        f"- **Kết luận xác minh:** Từ chối phản hồi suy đoán nhằm tuân thủ nghiêm ngặt chính sách bảo vệ trung thực học thuật (Zero-Hallucination Policy).\n"
                    )
            trace = self.log_action("gpu_finetune_honest_refusal_fast_path", {"length": len(refusal_report), "model": "honest_refusal_fast_path"})
            return {
                "final_report": refusal_report,
                "answer": refusal_report,
                "citations": [],
                "reasoning_trace": [trace],
            }

        final_report = ""
        report_data: dict[str, Any] = {}
        writer_usage: dict[str, Any] = {}

        # 1. Natural adaptive formatting vs full Academic Report Builder
        from utils.language import detect_explicit_answer_language, detect_language

        q_low = (query or "").lower()
        has_pdf_input = bool(
            state.get("document_id") or state.get("document_ids") or retrieved_docs or evidence_spans
        )
        target_lang = "vi" if has_pdf_input else (
            detect_explicit_answer_language(query) or detect_language(query, default="vi")
        )
        is_vi_query = target_lang == "vi"
        is_full_report_q = any(
            k in q_low
            for k in ("tóm tắt", "tổng quan", "báo cáo", "toàn diện", "/tom-tat", "summarize", "overview", "comprehensive report")
        )
        has_grounded_answer = len(str(answer or "").strip()) >= 40 and not re.search(r"[\u4e00-\u9fff]", str(answer or ""))

        if has_grounded_answer and not is_full_report_q:
            # Natural, direct response without forcing a rigid 4-section "# Báo cáo Nghiên cứu" wrapper
            # Build references directly in 0ms without triggering compile_academic_report_payload's extra LLM calls
            final_report = str(answer).strip()
            quick_refs = []
            seen_ref_keys: set[tuple[str, int]] = set()
            for sp in evidence_spans:
                if not isinstance(sp, dict):
                    continue
                d_id = str(sp.get("filename") or sp.get("title") or sp.get("doc_id") or sp.get("document_id") or "Tài liệu")
                d_id = re.sub(r"^(?:doc|gemini|openalex)_[a-f0-9]{6,12}_", "", d_id).replace("_", " ").strip()
                p_no = int(sp.get("page_no") or sp.get("page") or 1)
                if (d_id, p_no) in seen_ref_keys:
                    continue
                seen_ref_keys.add((d_id, p_no))
                preview = " ".join(str(sp.get("quote") or sp.get("text") or "").split())[:180]
                quick_refs.append({"ref_id": len(quick_refs) + 1, "title": d_id, "page_no": p_no, "preview": preview})
            report_data = {"references": quick_refs}
        elif self.settings.REMOTE_INFERENCE_URL and not has_grounded_answer:
            try:
                v_claims_text = "\n".join([f"- {c.get('claim_text') or c.get('text') or str(c)}" for c in verified_claims])
                prompt = f"Query: {query}\n\nAnswer:\n{answer}\n\nClaims:\n{v_claims_text}"

                res = llm_client.call_kaggle_specialist(
                    endpoint="api/writer",
                    payload={
                        "query": query,
                        "answer": answer,
                        "claims": verified_claims,
                        "adapter": "writer",
                        "language": "vi" if is_vi_query else "en",
                        "max_tokens": 1150,
                    },
                    fallback_prompt=prompt,
                    fallback_system="",
                    adapter="writer",
                    timeout=35.0,
                )
                if isinstance(res, dict) and isinstance(res.get("usage"), dict):
                    wu = res["usage"]
                    writer_usage = wu
                    self.logger.info(
                        f"[GPU Finetune Writer] engine={wu.get('engine')} "
                        f"tokens={wu.get('completion_tokens')} latency={wu.get('latency_sec')}s "
                        f"speed={wu.get('tok_per_sec')} tok/s"
                    )
                if isinstance(res, dict) and res.get("report"):
                    rep = str(res["report"])
                    has_chinese = bool(re.search(r"[\u4e00-\u9fff]", rep))
                    has_prompt_leak = any(k in rep for k in ("保留", "Tóm tắt Executives", "Danh mục Biên tập", "QUY TẮC BẮT BUỘC"))
                    # Ensure output report contains substantial Vietnamese when is_vi_query and no Chinese/prompt leak
                    if not has_chinese and not has_prompt_leak and (not is_vi_query or len(re.findall(r"[à-ỹÀ-Ỹ]", rep)) >= 25):
                        final_report = rep
                        report_data = res.get("metadata", {})
                        self.logger.info(f"[GPU Finetune Writer] DoRA Writer produced {len(final_report)} chars report in Vietnamese.")
                    else:
                        self.logger.info("[GPU Finetune Writer] Remote DoRA writer returned non-Vietnamese or leaked prompt; reconstructing with Vietnamese Academic Report Builder.")
            except Exception as e:
                self.logger.warning(f"[GPU Finetune Writer] Remote DoRA writer fallback to local report builder ({e})")

        # 2. Local Academic Report Builder fallback (via shared Writer core)
        norm_state = {
            **state,
            "verified_claims": verified_claims,
            "rejected_claims": rejected_claims,
            "retrieved_docs": retrieved_docs,
            "evidence_spans": evidence_spans,
        }
        if not final_report:
            final_report, report_data = compile_academic_report_payload(norm_state)  # type: ignore[arg-type]

        try:
            from agents.agent3_summarizer.components.prose_style import sanitize_summarizer_answer
            final_report = sanitize_summarizer_answer(final_report)
        except Exception:
            pass

        # Strip raw doc_<hex>_..._pN_cM identifiers from final_report prose & references
        final_report = re.sub(
            r"\b(?:doc|gemini)_[a-f0-9]{6,12}_([A-Za-z0-9À-ỹ_.-]+)",
            lambda m: re.sub(r"_p\d+_c\d+$", "", m.group(1)).replace("_", " ").strip(),
            final_report,
        )

        # 3. Ensure references metadata is populated for audit and citation tracking
        if not report_data.get("references"):
            _, fallback_data = compile_academic_report_payload(norm_state)  # type: ignore[arg-type]
            if fallback_data.get("references"):
                report_data["references"] = fallback_data["references"]

        # 4. Append a concise references footer whenever references exist and no references section is already present
        has_refs_section = any(
            h in final_report
            for h in ("Nguồn trích dẫn:", "Danh mục Tài liệu Trích dẫn", "Evidence References", "References:")
        )
        if report_data.get("references") and not has_refs_section:
            cited_in_text = {int(m) for m in re.findall(r"\[(\d+)\]", final_report) if m.isdigit()}
            all_refs = report_data["references"]
            if cited_in_text and (has_grounded_answer and not is_full_report_q):
                filtered_refs = [
                    r for i, r in enumerate(all_refs, 1)
                    if (int(r.get("ref_id", i)) if isinstance(r, dict) else i) in cited_in_text
                ]
                refs_to_render = filtered_refs or all_refs[:3]
            else:
                refs_to_render = all_refs

            ref_lines = []
            for i, r in enumerate(refs_to_render, 1):
                if isinstance(r, dict):
                    ref_id = r.get("ref_id", i)
                    title = r.get("title", "Tài liệu")
                    page_no = r.get("page_no", 1)
                    preview = r.get("preview", "")
                    ref_lines.append(f"[{ref_id}] **{title}** (Trang {page_no}). *\"{preview}...\"*")
                else:
                    ref_lines.append(f"[{i}] **Tài liệu** (Trang 1). *\"{str(r)}...\"*")
            ref_heading = (
                "\n\n---\n**Nguồn trích dẫn:**\n"
                if (has_grounded_answer and not is_full_report_q)
                else "\n\n## 4. Danh mục Tài liệu Trích dẫn (Evidence References)\n"
            )
            final_report += ref_heading + "\n".join(ref_lines)

        trace = self.log_action("gpu_finetune_report_written", {"length": len(final_report), "model": "lora_rslora", "usage": writer_usage})

        # Extract structured citations from final_report and state
        existing_citations = list(state.get("citations") or [])
        cited_markers = set(re.findall(r"\[(\d+)\]", final_report))
        for m in sorted(cited_markers):
            existing_citations.append({"id": f"ref_{m}", "source": f"Citation [{m}]"})
        page_markers = set(re.findall(r"(?:Page|Trang)\s*(\d+)", final_report, re.I))
        for p in sorted(page_markers):
            existing_citations.append({"id": f"page_{p}", "source": f"Page {p}"})

        return {
            "final_report": final_report,
            "written_report_data": report_data,
            "citations": existing_citations,
            "reasoning_trace": [trace],
        }
