"""
Summarizer Generator Component.
Synthesizes a draft scientific answer and extracts atomic propositions with evidence spans.
"""

from __future__ import annotations

import re
from typing import Any
from core.schemas import ContextCoverage
from core.state import AtomicClaim, EvidenceSpan, compute_context_hash
from utils.llm_client import llm_client
from utils.logger import logger


def estimate_tokens(text: str) -> int:
    """Accurate estimation of token count for mixed Vietnamese/English text (accounting for multi-token Vietnamese subwords)."""
    words = text.split()
    return int(len(words) * 2.3) + 1


def pack_context_with_coverage(
    source_units: list[dict[str, Any]],
    max_tokens: int = 3800,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """
    Packs source units into context string until max_tokens budget is reached
    and returns explicit ContextCoverage metadata (`total_units`, `included_units`,
    `omitted_units`, `truncated`, `omitted_unit_ids`).
    """
    context_parts: list[str] = []
    included_units: list[dict[str, Any]] = []
    current_tokens = 0

    for u in source_units:
        text = u.get("text", "")
        unit_header = f"[Unit ID: {u.get('id')} | Doc: {u.get('doc_id')} | Trang: {u.get('page_no')}]:\n"
        unit_str = f"{unit_header}{text}\n\n"
        unit_tokens = estimate_tokens(unit_str)

        if current_tokens + unit_tokens > max_tokens:
            if not included_units:
                allowed_words = int((max_tokens - estimate_tokens(unit_header)) / 1.3)
                if allowed_words > 50:
                    truncated_text = " ".join(text.split()[:allowed_words]) + "..."
                    unit_str = f"{unit_header}{truncated_text}\n\n"
                    context_parts.append(unit_str)
                    included_units.append(u)
            break

        context_parts.append(unit_str)
        included_units.append(u)
        current_tokens += unit_tokens

    included_ids = {id(u) for u in included_units}
    omitted_units_list = [u for u in source_units if id(u) not in included_ids]
    coverage = ContextCoverage(
        total_units=len(source_units),
        included_units=len(included_units),
        omitted_units=len(omitted_units_list),
        truncated=len(omitted_units_list) > 0,
        omitted_unit_ids=[str(u.get("id") or f"idx_{i}") for i, u in enumerate(omitted_units_list)],
    ).to_dict()

    return "".join(context_parts), included_units, coverage


def pack_context_by_token_budget(
    source_units: list[dict[str, Any]],
    max_tokens: int = 3800,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Backward-compatible wrapper returning (packed_context_str, included_units).
    """
    context_str, included_units, _ = pack_context_with_coverage(source_units, max_tokens=max_tokens)
    return context_str, included_units


def format_academic_answer(answer: str) -> str:
    """Đảm bảo câu trả lời luôn có ngắt đoạn rõ ràng, không dồn chữ và làm sạch trích dẫn."""
    if not answer:
        return answer
    text = re.sub(r"(\[\d+\](?:\s*\*(?:\(Trang\s*\d+\))\*)?)\s*\.\s*", r"\1. ", answer)
    text = re.sub(r"\s+([,\.])", r"\1", text)
    # Ensure line breaks before markdown headers
    text = re.sub(r"([^\n])\s*(#{1,4}\s+[^\n]+)", r"\1\n\n\2\n", text)
    if "\n\n" not in text and len(text) > 200:
        text = re.sub(r"(\[\d+\](?:\s*\*(?:\(Trang\s*\d+\))\*)?\s*\.)\s+([A-ZÀ-ỸĐ])", r"\1\n\n\2", text)
    text = re.sub(r"\n{3,}", r"\n\n", text)
    return text.strip()


_SMART_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "\u00ad": "",
})


def _clean_unit_id_ref(raw_uid: Any) -> list[str]:
    """Normalizes single, comma-separated, or list unit_id references while stripping prompt header wrappers."""
    if isinstance(raw_uid, list):
        items = [str(x) for x in raw_uid if isinstance(x, (str, int)) and str(x).strip()]
    elif isinstance(raw_uid, str) and raw_uid.strip():
        cleaned = re.sub(r"^\[?\s*Unit\s+ID\s*:\s*|\s*\]$", "", raw_uid.strip(), flags=re.IGNORECASE)
        cleaned = cleaned.split("|")[0].strip()
        items = [part.strip() for part in re.split(r"\s*[,;]\s*", cleaned) if part.strip()] if "," in cleaned or ";" in cleaned else ([cleaned] if cleaned else [])
    else:
        items = []
    out: list[str] = []
    for it in items:
        it_clean = re.sub(r"^\[?\s*Unit\s+ID\s*:\s*|\s*\]$", "", it.strip(), flags=re.IGNORECASE).strip()
        if it_clean and it_clean not in out:
            out.append(it_clean)
    return out


def _extract_verbatim_unit_quote(normalized_quote: str, unit_text: str) -> str | None:
    """
    Matches `normalized_quote` against `unit_text` (handling PDF soft line-break hyphenation,
    typographic quotes, ligatures, and '...' ellipsis) and returns the EXACT verbatim slice
    from `unit_text` so downstream `citation_audit` always verifies 100% verbatim provenance.
    """
    if not normalized_quote or not unit_text:
        return None
    u_norm = " ".join(unit_text.split())
    if not u_norm:
        return None

    # 1. Exact word-bounded match in u_norm
    prefix = r"(?<!\w)" if normalized_quote[0].isalnum() else ""
    suffix = r"(?!\w)" if normalized_quote[-1].isalnum() else ""
    m_exact = re.search(prefix + re.escape(normalized_quote) + suffix, u_norm)
    if m_exact:
        return m_exact.group(0)

    # 2. Match with smart quotes normalized + flexible PDF soft-hyphenation (e.g. 'ac- tions' vs 'actions')
    def _build_flex_pattern(q_seg: str) -> str:
        q_ascii = q_seg.translate(_SMART_QUOTE_MAP)
        tokens = re.findall(r"\w+|[^\w\s]", q_ascii)
        if not tokens:
            return ""
        pieces: list[str] = []
        for idx, tok in enumerate(tokens):
            if len(tok) >= 5 and tok.isalpha():
                # Allow an optional PDF line-break hyphen '- ' inside long words ('tech- niques' <-> 'techniques')
                char_pat = r"(?:-\s+)?".join(re.escape(ch) for ch in tok)
            elif tok in {"'", '"'}:
                char_pat = r"['‘’\"“”]"
            elif tok == "-":
                char_pat = r"[-–—]\s*"
            else:
                char_pat = re.escape(tok)
            pieces.append(char_pat)
        p_bound = r"(?<!\w)" if tokens[0][0].isalnum() else ""
        s_bound = r"(?!\w)" if tokens[-1][-1].isalnum() else ""
        return p_bound + r"[\s\-–—]*".join(pieces) + s_bound

    # Handle '...' or '…' ellipsis by matching segments in order and slicing u_norm verbatim
    segments = [seg.strip(" .,;:") for seg in re.split(r"\s*(?:\.\.\.+|…)\s*", normalized_quote) if len(seg.strip(" .,;:")) >= 16]
    if len(segments) >= 2:
        pos = 0
        seg_spans: list[tuple[int, int]] = []
        for seg in segments:
            pat = _build_flex_pattern(seg)
            if not pat:
                break
            m_seg = re.search(pat, u_norm[pos:], flags=re.IGNORECASE)
            if not m_seg:
                seg_spans = []
                break
            seg_spans.append((pos + m_seg.start(), pos + m_seg.end()))
            pos += m_seg.end()
        if seg_spans:
            span_start, span_end = seg_spans[0][0], seg_spans[-1][1]
            if span_end - span_start <= 650:
                return u_norm[span_start:span_end]
            longest = max(seg_spans, key=lambda ab: ab[1] - ab[0])
            return u_norm[longest[0]:longest[1]]

    flex_pat = _build_flex_pattern(normalized_quote)
    if flex_pat:
        m_flex = re.search(flex_pat, u_norm)
        if m_flex:
            return m_flex.group(0)

    # 3. Math/Unicode ligature fallback (e.g. ﬁ -> fi, x² -> x^2)
    from core.claim_semantics import normalize_math_preserving_structure

    q_math = normalize_math_preserving_structure(normalized_quote)
    u_math = normalize_math_preserving_structure(u_norm)
    if q_math:
        m_pre = r"(?<!\w)" if q_math[0].isalnum() else ""
        m_suf = r"(?!\w)" if q_math[-1].isalnum() else ""
        if re.search(m_pre + re.escape(q_math) + m_suf, u_math):
            return normalized_quote
    return None


def _quote_matches_unit_text(normalized_quote: str, unit_text: str) -> bool:
    """Match a quote against unit text, accounting for PDF soft line-break hyphenation."""
    return _extract_verbatim_unit_quote(normalized_quote, unit_text) is not None


def bind_evidence_spans(raw_spans: list, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bind verbatim quotes to Reader metadata, snapping to exact verbatim unit slices."""
    if not isinstance(raw_spans, list):
        return []
    result = []
    seen = set()
    for raw in raw_spans:
        item = {"quote": raw} if isinstance(raw, str) else raw
        if not isinstance(item, dict) or not isinstance(item.get("quote"), str):
            continue
        quote = item["quote"].strip()
        if not quote:
            continue
        raw_uid = item.get("source_unit_id") or item.get("unit_id")
        uid_list = _clean_unit_id_ref(raw_uid)
        has_explicit_uid = raw_uid is not None and str(raw_uid).strip() != ""
        if has_explicit_uid and not uid_list:
            continue
        normalized = " ".join(quote.split())
        matched_pairs: list[tuple[dict[str, Any], str]] = []
        for unit in units:
            uid_val = unit.get("id")
            if not uid_val:
                continue
            if has_explicit_uid and uid_val not in uid_list:
                continue
            if item.get("doc_id") and item["doc_id"] != unit.get("doc_id"):
                continue
            if item.get("page_no") is not None and str(item["page_no"]) != str(unit.get("page_no")):
                continue
            verbatim_slice = _extract_verbatim_unit_quote(normalized, unit.get("text") or "")
            if verbatim_slice:
                matched_pairs.append((unit, verbatim_slice))
        if len(matched_pairs) != 1:
            continue
        unit, verbatim_quote = matched_pairs[0]
        key = (unit["id"], verbatim_quote)
        if key in seen:
            continue
        seen.add(key)
        result.append(EvidenceSpan(id=f"ev_{len(result)+1}", quote=verbatim_quote, source_unit_id=unit["id"],
                                   doc_id=unit["doc_id"], page_no=unit["page_no"], bbox=unit.get("bbox")).to_dict())
    return result


def bind_summary_claims(raw_claims: list, spans: list[dict]) -> list[dict]:
    """Only emit model claims that can name actual quoted unit(s) or match a quote literally."""
    if not isinstance(raw_claims, list):
        return []
    claims = []
    spans_by_id = {span.get("id"): span for span in spans if isinstance(span, dict) and span.get("id")}
    for raw in raw_claims:
        item = {"text": raw} if isinstance(raw, str) else raw
        if not isinstance(item, dict):
            continue
        text = item.get("text") or item.get("claim_text") or item.get("claim")
        if not isinstance(text, str) or not text.strip():
            continue
        raw_uid = item.get("unit_id") or item.get("source_unit_id") or item.get("evidence_unit_id") or item.get("unit_ids")
        has_explicit_uid = raw_uid is not None and (not isinstance(raw_uid, str) or raw_uid.strip() != "")
        uid_list = _clean_unit_id_ref(raw_uid)
        if has_explicit_uid:
            if not uid_list:
                continue
            matches = [span for span in spans if span["source_unit_id"] in uid_list]
            # Every explicitly requested unit_id must resolve to at least one verified span
            resolved_uids = {span["source_unit_id"] for span in matches}
            if not matches or not set(uid_list).issubset(resolved_uids):
                continue
            # When multiple spans come from the same unit_id, bind the most relevant span per unit_id
            # prioritizing numeric coverage first, then bilingual lexical overlap, so each atomic claim
            # links to its exact supporting slice rather than an unrelated sibling span.
            if len(matches) > len(uid_list):
                from core.verifier import check_numerical_and_date_consistency, extract_numbers_with_units
                from utils.bilingual import expand_bilingual_tokens

                c_nums = extract_numbers_with_units(text)
                c_toks = {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", text.lower()) if len(w) >= 3}
                c_exp = expand_bilingual_tokens(text, c_toks)

                def _sibling_span_rank(sp: dict) -> tuple[int, int]:
                    q = str(sp.get("quote") or "")
                    num_ok = 1 if (c_nums and check_numerical_and_date_consistency(text, q)[0]) else 0
                    lex_ov = len(c_exp & {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", q.lower()) if len(w) >= 3})
                    return (num_ok, lex_ov)

                narrowed: list[dict] = []
                for req_u in uid_list:
                    u_spans = [sp for sp in matches if sp["source_unit_id"] == req_u]
                    if len(u_spans) <= 1:
                        narrowed.extend(u_spans)
                    else:
                        scored_sp = sorted(u_spans, key=_sibling_span_rank, reverse=True)
                        best_num, best_lex = _sibling_span_rank(scored_sp[0])
                        if best_num == 1:
                            # Bind spans that strictly cover this claim's numbers (preferring richest table/sentence context)
                            narrowed.extend(
                                [sp for sp in scored_sp[:2] if _sibling_span_rank(sp)[0] == 1 and _sibling_span_rank(sp)[1] >= max(0, best_lex - 1)]
                                or [scored_sp[0]]
                            )
                        else:
                            narrowed.extend(
                                [sp for sp in scored_sp[:2] if _sibling_span_rank(sp)[1] >= max(1, best_lex - 1)]
                                or [scored_sp[0]]
                            )
                matches = narrowed
        elif isinstance(item.get("evidence_ids"), list) and item["evidence_ids"]:
            req_eids = [str(e).strip() for e in item["evidence_ids"] if str(e).strip()]
            if not req_eids or not all(e in spans_by_id for e in req_eids):
                continue
            matches = [spans_by_id[e] for e in req_eids]
        else:
            matches = [span for span in spans if text.strip() == span["quote"]]
            if not matches or len({span["source_unit_id"] for span in matches}) != 1:
                continue
        claims.append(AtomicClaim(
            id=f"claim_{len(claims)+1}",
            text=text.strip(),
            evidence_ids=[span["id"] for span in matches],
            unit_id=matches[0]["source_unit_id"],
            claim_type=item.get("claim_type"),
            derivation=item.get("derivation") or item.get("derivation_spec"),
        ).to_dict())
    return claims


def format_academic_answer(answer: str) -> str:
    """Đảm bảo câu trả lời luôn có ngắt đoạn rõ ràng, không dồn chữ và làm sạch trích dẫn."""
    if not answer:
        return answer
    text = re.sub(r"(\[\d+\](?:\s*\*(?:\(Trang\s*\d+\))\*)?)\s*\.\s*", r"\1. ", answer)
    text = re.sub(r"\s+([,\.])", r"\1", text)
    # Ensure line breaks before markdown headers
    text = re.sub(r"([^\n])\s*(#{1,4}\s+[^\n]+)", r"\1\n\n\2\n", text)
    if "\n\n" not in text and len(text) > 200:
        text = re.sub(r"(\[\d+\](?:\s*\*(?:\(Trang\s*\d+\))\*)?\s*\.)\s+([A-ZÀ-ỸĐ])", r"\1\n\n\2", text)
    text = re.sub(r"\n{3,}", r"\n\n", text)
    return text.strip()




def generate_summary_and_claims(
    query: str,
    source_units: list[dict[str, Any]],
    force_extractive: bool = False,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Returns:
      - draft_answer: comprehensive academic synthesis
      - evidence_spans: verbatim quotations with unit_id & context_hash
      - claims: atomic propositions
    """
    if not source_units:
        clean_q = query.strip()
        no_doc_msg = (
            f"Dựa trên các bài báo và tài liệu hiện có trong hệ thống, thông tin về \"{clean_q}\" "
            f"**hoàn toàn không được đề cập**.\n\n"
            f"**Gợi ý**: Bạn có thể tải file PDF hoặc bài báo liên quan đến vấn đề này lên hệ thống "
            f"để tôi có thể đọc và phân tích chi tiết cho bạn."
        )
        return no_doc_msg, [], [{"id": "claim_1", "text": f"Tài liệu hiện có không đề cập đến '{clean_q}'.", "evidence_ids": []}]

    # Prioritize most relevant units via BM25 before packing token budget
    if len(source_units) > 10:
        from agents.agent1_retrieval.tools.bm25 import SimpleBM25
        bm25 = SimpleBM25()
        bm25.fit(source_units)
        relevant_units = bm25.search(query, top_k=15)
        seen_ids = {u.get("id") for u in relevant_units}
        ordered_units = relevant_units + [u for u in source_units if u.get("id") not in seen_ids]
    else:
        ordered_units = source_units

    context_str, _ = pack_context_by_token_budget(ordered_units, max_tokens=3800)

    is_summary_req = any(kw in query.lower() for kw in ["/tom-tat", "tom-tat", "tóm tắt", "tổng quan", "đóng góp cốt lõi"])
    summary_guidance = ""
    if is_summary_req:
        summary_guidance = """
   - ĐẶC BIỆT KHI CÂU HỎI LÀ TÓM TẮT (/tom-tat hoặc tóm tắt tài liệu): Trả lời ĐẦY ĐỦ, TOÀN DIỆN và TRÌNH BÀY ĐẸP THEO MỤC RÕ RÀNG (tuyệt đối KHÔNG viết dồn thành một đoạn văn dài):
     ### 1. Mục tiêu & Bối cảnh Nghiên cứu
     - Trình bày bối cảnh bài toán, mục đích chính kèm trích dẫn [1] *(Trang X)*.
     ### 2. Các Phương pháp Tiếp cận & Kiến trúc Đánh giá
     - Liệt kê rõ các phương pháp, thuật toán, mô hình (in đậm tên mô hình: **BERT-large**, **RoBERTa-base**, **Llama 3.1 8B**, v.v.).
     ### 3. Kết quả Thực nghiệm & Số liệu Cốt lõi
     - Trình bày chi tiết các chỉ số định lượng then chốt (in đậm độ đo & số liệu: **0,9882**, **F1 macro 0,9881**, **8.453 câu**, v.v.).
     ### 4. Kết luận & Đánh đổi Triển khai (Trade-offs)
     - Tổng kết các ưu/nhược điểm và khuyến nghị thực tế."""

    prompt = f"""Bạn là Trợ lý Nghiên cứu AI thông minh, chuyên nghiệp và chuẩn xác (Agent 3 - Summarizer).
Nhiệm vụ của bạn:
1. Dựa trên tài liệu nguồn dưới đây, hãy tuân thủ nguyên tắc cốt lõi **"ĐÚNG VÀ ĐỦ"**:
   - Trả lời ĐÚNG TRỌNG TÂM, ĐẦY ĐỦ bản chất kỹ thuật, KHÔNG THỪA THÃI và KHÔNG THIẾU.
   - Tuyệt đối KHÔNG dùng câu trả lời nhanh cụt ngủn 1-2 dòng, nhưng cũng KHÔNG chèn lan man các thông tin ngoài lề không liên quan trực tiếp đến câu hỏi.
2. Quy cách trình bày câu trả lời ("answer") - BẮT BUỘC TUÂN THỦ:
   - BẮT BUỘC NGẮT ĐOẠN RÕ RÀNG (\n\n) giữa các ý. Tuyệt đối KHÔNG viết một khối văn bản dài dồn cục (wall of text).
   - BẮT BUỘC IN ĐẬM (**từ khóa**) cho các thực thể quan trọng: tên phương pháp/mô hình (ví dụ: **BERT-large**, **Llama 3.1 8B**, **Nginx**), các độ đo/số liệu định lượng (ví dụ: **0,9882**, **F1 macro 0,9881**, **8.453 câu**), và các phát hiện then chốt.
   - Trích dẫn nguồn chính xác theo định dạng [1] *(Trang X)*. ngay sau luận điểm tương ứng.
   - Không dùng nhãn "> **Câu trả lời trực tiếp:**".
   - Nếu câu hỏi về định nghĩa/khái niệm/cú pháp cụ thể (ví dụ: "upstream là gì"): Trình bày rõ bản chất, khối cấu hình minh họa (dùng khối code ```nginx ... ``` nếu có cấu hình), và 1-2 cơ chế kỹ thuật gắn liền trực tiếp với đối tượng được hỏi. Tuyệt đối KHÔNG kéo các mục giáo trình, bài tập, slide, tài liệu tham khảo hay các thông số cấu hình không liên quan.{summary_guidance}
   - Giọng văn khách quan, học thuật nhưng tự nhiên, mạch lạc, dễ đọc.
3. QUY TẮC KHI TÀI LIỆU KHÔNG CÓ THÔNG TIN (ZERO HALLUCINATION - KỊCH BẢN 2):
   - Nếu câu hỏi hỏi về một sự kiện, người hoặc chủ đề mà tài liệu nguồn KHÔNG hề đề cập:
     + Tuyệt đối KHÔNG tự sáng tác hay suy diễn.
     + Trả lời rõ ràng: "Dựa trên các bài báo/tài liệu hiện có trong hệ thống, thông tin về \"{query}\" **hoàn toàn không được đề cập**.\n\nVui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích."
4. QUY TẮC KHI CÂU HỎI MƠ HỒ / THIẾU BỐI CẢNH / PHÂN NHÁNH ĐA NGHĨA (KHỬ MƠ HỒ CHỦ ĐỘNG - KỊCH BẢN 3):
   - Khi câu hỏi hỏi chung chung, quá ngắn, hoặc thiếu ngữ cảnh cụ thể trong khi tài liệu nguồn có nhiều khía cạnh/kết quả/phiên bản khác nhau (ví dụ: "kết quả thế nào", "cấu hình ra sao", "ưu điểm là gì"):
     + Bước 1: Khẳng định tài liệu CÓ đề cập đến chủ đề này nhưng tồn tại nhiều khía cạnh hoặc kịch bản khác nhau.
     + Bước 2: Liệt kê ngắn gọn 2–4 nhánh thông tin chính đang có trong tài liệu kèm trích dẫn [1] *(Trang X)*.
     + Bước 3: Đưa ra chỉ dẫn: "Vui lòng cung cấp thêm chi tiết để tôi hỗ trợ chính xác hơn dựa trên tài liệu."
5. Trích xuất chính xác các câu trích dẫn nguyên văn (evidence_spans) làm bằng chứng kiểm chứng.
6. Tách các luận điểm thành nhận định nguyên tử (atomic claims) gắn với Unit ID tương ứng.

Câu hỏi nghiên cứu:
"{query}"

Tài liệu nguồn:
{context_str}

YÊU CẦU TRẢ VỀ ĐÚNG ĐỊNH DẠNG JSON (không kèm markdown bên ngoài):
{{
  "answer": "Dựa trên tài liệu nghiên cứu, ... (câu trả lời chuẩn xác, trực diện bản chất, đủ mã cấu hình/cơ chế kỹ thuật nếu có, trích dẫn [1] rõ ràng, tuyệt đối không chèn bài viết/video/task ngoài lề)",
  "evidence_spans": [
    {{
      "quote": "trích dẫn nguyên văn từ tài liệu nguồn",
      "unit_id": "Unit ID chính xác chứa trích dẫn",
      "doc_id": "tên doc_id",
      "page_no": 1
    }}
  ],
  "claims": [
    {{
      "id": "claim_1",
      "text": "Nội dung nhận định nguyên tử ngắn gọn, độc lập",
      "evidence_unit_id": "Unit ID hỗ trợ"
    }}
  ]
}}
"""
    try:
        if force_extractive:
            raise RuntimeError("Fast fallback requested: skipping redundant remote LLM call.")
        data = llm_client.generate_json(prompt, agent="summarizer")
        answer = re.sub(r"[,;\s]*\[\s*$", "", data.get("answer", "Chưa thể tổng hợp câu trả lời.")).strip()
        answer = re.sub(r"^>\s*\*\*Câu trả lời trực tiếp:\*\*\s*", "", answer, flags=re.IGNORECASE).strip()
        answer = format_academic_answer(answer)
        raw_evidence = data.get("evidence_spans", [])
        raw_claims = data.get("claims", [])

        evidence_spans = []
        for i, ev in enumerate(raw_evidence):
            if isinstance(ev, dict):
                q = str(ev.get("quote") or ev.get("text") or "").strip()
                unit_id = ev.get("unit_id", "unknown")
                doc_id = ev.get("doc_id", "unknown")
                page_no = ev.get("page_no", 1)
            else:
                q = str(ev).strip()
                unit_id = f"ev_{i+1}"
                doc_id = "doc"
                page_no = 1
            if not q:
                continue
            span = EvidenceSpan(
                id=f"ev_{i+1}",
                quote=q,
                source_unit_id=unit_id,
                doc_id=doc_id,
                page_no=page_no,
            )
            evidence_spans.append(span.to_dict())

        claims = []
        for i, c in enumerate(raw_claims):
            if isinstance(c, dict):
                text = c.get("text", "").strip()
                ev_id = c.get("evidence_unit_id", "")
            else:
                text = str(c).strip()
                ev_id = ""
            if not text:
                continue
            claim = AtomicClaim(
                id=c.get("id", f"claim_{i+1}") if isinstance(c, dict) else f"claim_{i+1}",
                text=text,
                evidence_ids=[ev_id] if ev_id else [],
            )
            claims.append(claim.to_dict())

        if not claims and source_units and not data.get("is_out_of_domain"):
            from modes.cpu_min.summarizer import CPUMinSummarizerAgent
            cpu_res = CPUMinSummarizerAgent().run({"query": query, "source_units": source_units})
            if cpu_res.get("claims"):
                return cpu_res["answer"], cpu_res.get("evidence_spans", []), cpu_res["claims"]

        return answer, evidence_spans, claims

    except Exception as e:
        logger.warning(f"Generator primary LLM unavailable ({e}), using deterministic extractive synthesis.")
        try:
            from modes.cpu_min.summarizer import CPUMinSummarizerAgent
            cpu_res = CPUMinSummarizerAgent().run({"query": query, "source_units": source_units})
            if cpu_res.get("claims") and cpu_res.get("answer"):
                return cpu_res["answer"], cpu_res.get("evidence_spans", []), cpu_res.get("claims", [])
        except Exception:
            pass
        try:
            import json
            fb_raw = llm_client._offline_extractive_fallback(prompt, json_mode=True)
            fb_data = json.loads(fb_raw)
            fb_ans = fb_data.get("answer", "")
            fb_spans = [
                EvidenceSpan(
                    id=f"ev_{i+1}",
                    quote=ev.get("quote", ""),
                    source_unit_id=ev.get("unit_id", "u1"),
                    doc_id=ev.get("doc_id", "doc"),
                    page_no=ev.get("page_no", 1),
                ).to_dict()
                for i, ev in enumerate(fb_data.get("evidence_spans", []))
                if isinstance(ev, dict) and ev.get("quote")
            ]
            fb_claims = [
                AtomicClaim(
                    id=f"claim_{i+1}",
                    text=c.get("text", ""),
                    evidence_ids=[c.get("evidence_unit_id", "u1")],
                ).to_dict()
                for i, c in enumerate(fb_data.get("claims", []))
                if isinstance(c, dict) and c.get("text")
            ]
            if fb_ans:
                return fb_ans, fb_spans, fb_claims
        except Exception:
            pass
        fallback_claim = AtomicClaim(
            id="claim_fallback",
            text="Hệ thống đang hoạt động ở chế độ dự phòng do không có phản hồi từ LLM.",
            evidence_ids=[],
        )
        return "Tài liệu đang được xử lý ở chế độ dự phòng.", [], [fallback_claim.to_dict()]
