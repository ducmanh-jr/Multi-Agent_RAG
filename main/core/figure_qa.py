"""Select figures from the current PDFs and ground visual answers in their original crops."""

import math
import re
import unicodedata
from pathlib import Path

from agents.agent5_writer.components.report_builder import build_citation_references
from core.claim_semantics import (
    extract_directed_entity_pairs,
    extract_entity_quantity_bindings,
)
from core.figure_reader import (
    _resolve_vision_provider,
    read_figure,
    read_page_equations_latex,
    read_scanned_page_vision,
)
from core.pdf_figures import extract_pdf_figures, figure_reference, render_pdf_figure
from core.pdf_ingest import compute_file_sha256, get_cached_page_ocr, is_garbled_ocr_text
from core.state import AgentState, AtomicClaim, EvidenceSpan, SourceUnit
from core.verifier import check_numerical_and_date_consistency, extract_numbers_and_years
from utils.bilingual import expand_bilingual_tokens
from utils.logger import logger


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
                   if not unicodedata.combining(c))


_FIG_NUM = r"[a-z]?\d+(?:[.-]\d+)*(?:[a-z])?"
_NUMBERED = re.compile(rf"\b(?:fig(?:ure)?s?\.?|hinh|bieu do|so do)\s*(?:so\s*)?({_FIG_NUM})\b")
_VISUAL_UNAMBIGUOUS = re.compile(
    r"\b(?:figures?|fig\.|plots?|charts?|diagrams?|graphs?|photographs?|"
    r"bieu do|do thi|so do|hinh|anh minh hoa|buc anh|hinh chup|"
    r"cot nao|which (?:bar|column)|tallest bar|shortest bar|truc tung|truc hoanh)\b"
)
# Pure grammatical (domain-agnostic) visual anchoring for the ambiguous nouns `ảnh` (VI) and `image`/`picture` (EN):
# triggers ONLY when anchored by a visual inspection verb or a deictic demonstrative / page-or-figure locator,
# NEVER when `ảnh`/`image` merely appears inside an arbitrary domain noun phrase (e.g., medical imaging,
# electron microscopy images, thermal infrared images, astronomical spectroscopy images, X-ray datasets).
_VI_VISUAL_VERB_ANCHOR = re.compile(
    r"\b(?:xem|hiển\s+thị|cho\s+xem|trích\s+xuất|mô\s+tả|nhìn\s+vào|quan\s+sát|phóng\s+to|cắt)"
    r"(?:\s+(?:lại|kỹ|rõ|thử|các|những|tấm|bức))?\s+(?:hình\s+)?ảnh\b(?!\s+hưởng)"
)
_VI_IMAGE_DEICTIC_ANCHOR = re.compile(
    r"\b(?:hình\s+)?ảnh\b(?!\s+hưởng)(?:\s+[^\s,.;:?!]+){0,6}\s+"
    r"(?:này|đó|kia|nào|minh\s+họa|số\s*\d+|(?:ở\s+)?trang\s+\d+)\b"
)
_EN_VISUAL_IMAGE_ANCHOR = re.compile(
    r"\b(?:show|display|describe|inspect|crop|extract|view|zoom(?:\s+in\s+on)?|look\s+at)"
    r"(?:\s+(?:me|us|the|this|that|these))?(?:\s+[a-z0-9-]+){0,3}\s+(?:images?|pictures?)\b"
    r"|\b(?:images?|pictures?)\s+(?:shown|above|below|(?:on\s+)?page\s+\d+|number\s*\d+)\b"
    r"|\b(?:in|on)\s+(?:this|that|the)\s+(?:[a-z0-9-]+\s+){0,3}(?:image|picture)\b"
    r"(?!\s+(?:classification|dataset|benchmark|processing|screening|recognition|segmentation|retrieval|compression|generation|synthesis|analysis|model|task))"
)
_GENERIC = set("""
    figure figures fig hinh anh minh hoa bieu do thi chart diagram image picture plot graph paper page trang
    the of and how what which is are does did this that these from for show me please explain describe used
    trong tai lieu bai bao cho biet ve nao cua va thi la gi hay toi trich xuat xem co cac nhung o tren
    duoi voi lien quan the hien ket qua gia tri nhan xet bao nhieu mau cao thap nhat ben phai trai
""".split())


def _tokens(text: str) -> set[str]:
    folded = _fold(text)
    base = {word for word in re.findall(r"[a-z0-9]+", folded)
            if len(word) >= 2 and not word.isdigit() and word not in _GENERIC}
    # Preserve single-letter math/matrix/panel identifiers (e.g. 'matrix A', 'ma tran B', '(a)')
    for m in re.finditer(r"\b(?:matrix|ma\s+tran|vector|block|khoi|nhanh)\s+([a-z])\b", folded):
        base.add(f"sym_{m.group(1)}")
    for m in re.finditer(r"(?<![a-z0-9])([A-Z])(?:\s*=|\s+and\s+[A-Z]\b)", text or ""):
        base.add(f"sym_{m.group(1).lower()}")
    return base


def _select(query: str, catalog: list[dict], *, planner_requires_figure: bool | None = None) -> dict:
    normalized = _fold(query)
    # Strip common non-visual compound phrases containing "hình" / "graph" / "đồ thị"
    # (note: `hinh anh` is stripped here so bare `hinh` does not fire on domain phrases like
    # "chẩn đoán hình ảnh ..."; anchored `hình ảnh ... này / trang N` is still caught by `_VI_IMAGE_DEICTIC_ANCHOR`).
    visual_query = re.sub(
        r"\b(?:mo|tinh|dien|loai|doi|tao|cau|trinh)\s+hinh\b|\bhinh\s+anh\b",
        " ",
        normalized,
    )
    visual_query = re.sub(
        r"\b(?:graph\s+neural\s+networks?|graph\s+theory|knowledge\s+graphs?|do\s+thi\s+tri\s+thuc)\b",
        " ",
        visual_query,
    )
    numbers = []
    for match in _NUMBERED.finditer(visual_query):
        numbers.append(match[1])
        rest = visual_query[match.end():]
        while more := re.match(rf"\s*(?:,|/|&|\band\b|\bva\b)\s*({_FIG_NUM})\b", rest):
            numbers.append(more[1])
            rest = rest[more.end():]
    numbers = list(dict.fromkeys(numbers))

    q_cf = (query or "").casefold()
    anchored_image_vi = bool(_VI_VISUAL_VERB_ANCHOR.search(q_cf) or _VI_IMAGE_DEICTIC_ANCHOR.search(q_cf))
    anchored_image_en = bool(_EN_VISUAL_IMAGE_ANCHOR.search(normalized))
    has_unambiguous_visual = bool(_VISUAL_UNAMBIGUOUS.search(visual_query))
    structural_explicit = bool(numbers or anchored_image_vi or anchored_image_en or has_unambiguous_visual)

    # Combine domain-agnostic structural signal with Supervisor Planner LLM intent when available:
    # - Explicit figure number (`Figure 2`, `Hình 1`) always takes precedence.
    # - `planner_requires_figure=True` catches implicit visual requests in any domain/phrasing.
    # - `planner_requires_figure=False` suppresses ambiguous noun triggers unless a numbered figure or visual verb is explicit.
    if numbers:
        explicit = True
    elif planner_requires_figure is True:
        explicit = True
    elif planner_requires_figure is False:
        explicit = bool(_VI_VISUAL_VERB_ANCHOR.search(q_cf) or anchored_image_en)
    else:
        explicit = structural_explicit
    pages = {int(p) for p in re.findall(r"\b(?:page|trang)\s+(\d{1,5})\b", normalized)}
    if pages:
        catalog = [f for f in catalog if f["page_no"] in pages]
    terms = _tokens(query)
    translated = set().union(*(_tokens(t) for t in expand_bilingual_tokens(query, set())))

    def scores(fig):
        caption = _tokens(fig.get("caption", ""))
        labels = _tokens(fig.get("embedded_text", ""))
        ocr_extra = _tokens(fig.get("ocr_text", ""))
        if not ocr_extra and fig.get("kind") == "scan" and fig.get("source_path"):
            try:
                sha = compute_file_sha256(fig["source_path"])
                cached = get_cached_page_ocr(sha, int(fig.get("page_no", 1)))
                if cached and cached.get("text"):
                    ocr_extra = _tokens(cached["text"])
            except Exception:
                ocr_extra = set()
        all_labels = labels | ocr_extra
        title = _tokens(fig.get("doc_id", ""))
        return (len(terms & title), 3 * len(terms & caption) + 2 * len(terms & all_labels)
                + 2 * len(translated & caption) + len(translated & all_labels))

    ranked = sorted(catalog, key=lambda f: scores(f) if numbers else scores(f)[::-1], reverse=True)
    selected = []
    status = "matched"
    if numbers:
        for number in numbers:
            matches = [f for f in ranked if number in _NUMBERED.findall(_fold(f.get("label", "")))]
            if not matches:
                status = "missing"
                break
            if len(matches) > 1 and scores(matches[0]) == scores(matches[1]):
                status = "ambiguous"
                break
            selected.append(matches[0])
    elif explicit:
        hits = [f for f in ranked if scores(f)[1] > 0]
        wants_multi = bool(re.search(r"\b(?:list|all|cac hinh|liet ke|nhung hinh|hinh nao|figures|charts|diagrams)\b", normalized))
        if hits:
            if not wants_multi and (len(hits) == 1 or scores(hits[0])[1] >= max(4, int(scores(hits[1])[1] * 1.5))):
                selected = hits[:1]
            else:
                selected = hits[:2]
        elif len(ranked) == 1:
            selected = ranked
        elif ranked and wants_multi:
            selected = ranked[:3]
        else:
            status = "ambiguous" if ranked else "missing"
    else:
        # Ordinary text questions may use a figure's actual caption, labels, or full-page scan OCR as evidence.
        selected = [f for f in ranked if scores(f)[1] >= 5][:2]
        if not selected:
            scans = [f for f in ranked if f.get("kind") == "scan" and (scores(f)[1] >= 1 or len(ranked) <= 2)]
            if scans:
                selected = scans[:2]
    return {
        "explicit": explicit, "status": status,
        "figures": selected[:3] if status == "matched" else [],
        "choices": list(dict.fromkeys(f'{f.get("doc_id")} · {f.get("label") or "hình"} · trang {f["page_no"]}'
                                      for f in ranked))[:5] if status == "ambiguous" else [],
    }


def figure_context(state: AgentState) -> dict:
    return (state.get("document_schema") or {}).get("figure_evidence") or {}


def cross_check_figure_reading(fig: dict) -> dict:
    """
    Cross-checks pixel/vision observations against extractable PDF text (caption + embedded labels +
    body reference + OCR) on the full tuple `(entity/series, value, unit, direction)`:
      1. Detects swapped entity/series values (e.g., source `A = 81%, B = 92%` vs vision `A = 92%, B = 81%`)
         and marks `"entity_value_conflict"` instead of `"corroborated"`.
      2. Separates directly printed numbers (`printed_values`) from axis-estimated values (`axis_estimated_values`).
    """
    reading = fig.get("reading") or {}
    method = reading.get("method") or "unavailable"
    visual_text = (reading.get("text") or "").strip()
    structured = reading.get("structured") if isinstance(reading.get("structured"), dict) else {}
    printed_vals = list(structured.get("printed_values") or [])
    axis_est_vals = list(structured.get("axis_estimated_values") or [])

    if method not in {"vision", "ocr"} or not visual_text:
        return {
            "status": "not_applicable",
            "unverified_numbers": [],
            "printed_values": printed_vals,
            "axis_estimated_values": axis_est_vals,
        }

    nums = extract_numbers_and_years(visual_text)
    if not nums:
        return {
            "status": "no_numeric_claims",
            "unverified_numbers": [],
            "printed_values": printed_vals,
            "axis_estimated_values": axis_est_vals,
        }

    pdf_parts = [
        fig.get("caption") or "",
        fig.get("embedded_text") or "",
        fig.get("ocr_text") or "",
        (fig.get("reference") or {}).get("text") or "",
    ]
    pdf_text = "\n".join(p for p in pdf_parts if p).strip()
    if pdf_text:
        # Collapse PDF comma-space thousands formatting (`1, 038, 240` -> `1,038,240`) so numeric comparison stays accurate.
        pdf_text = re.sub(r"(?<=\d),\s+(?=\d{3}\b)", ",", pdf_text)
    if not pdf_text:
        return {
            "status": "visual_only_numbers",
            "unverified_numbers": nums,
            "printed_values": printed_vals,
            "axis_estimated_values": axis_est_vals,
            "value_source": "axis_estimated" if axis_est_vals else "visual_only",
        }

    # 1. Verify entity–series–value–unit tuple bindings & comparative direction (catches A/B swap!)
    vis_bindings = extract_entity_quantity_bindings(visual_text)
    pdf_bindings = extract_entity_quantity_bindings(pdf_text)
    conflicts: list[str] = []
    if vis_bindings and pdf_bindings:
        for vb in vis_bindings:
            same_ent = [pb for pb in pdf_bindings if pb["entity_key"] == vb["entity_key"]]
            if same_ent:
                # Entity exists in PDF reference/labels: at least one binding for that entity must match value & unit!
                if not any(
                    math.isclose(vb["value"], pb["value"], abs_tol=0.05)
                    and (not vb["unit"] or not pb["unit"] or vb["unit"] == pb["unit"])
                    for pb in same_ent
                ):
                    conflicts.append(
                        f"{vb['entity']}={vb['value']}{vb['unit']} (PDF={same_ent[0]['value']}{same_ent[0]['unit']})"
                    )

    # Also check directed comparative reversals (e.g. "Method A exceeds Method B" when PDF has A=81%, B=92%)
    vis_pairs = extract_directed_entity_pairs(visual_text)
    pdf_pairs = extract_directed_entity_pairs(pdf_text)
    for i in range(len(pdf_bindings)):
        for j in range(i + 1, len(pdf_bindings)):
            b1, b2 = pdf_bindings[i], pdf_bindings[j]
            if b1["unit"] == b2["unit"] and b1["entity_key"] != b2["entity_key"] and not math.isclose(b1["value"], b2["value"], abs_tol=1e-9):
                hi, lo = (b1["entity_key"], b2["entity_key"]) if b1["value"] > b2["value"] else (b2["entity_key"], b1["entity_key"])
                if (hi, lo) not in pdf_pairs:
                    pdf_pairs.append((hi, lo))
    for v_hi, v_lo in vis_pairs:
        if (v_lo, v_hi) in pdf_pairs:
            conflicts.append(f"comparative_swap:{v_hi}>{v_lo}")

    if conflicts:
        return {
            "status": "entity_value_conflict",
            "conflicts": conflicts,
            "unverified_numbers": conflicts,
            "printed_values": printed_vals,
            "axis_estimated_values": axis_est_vals,
        }

    num_ok, date_ok, missing = check_numerical_and_date_consistency(visual_text, pdf_text)
    # Any axis-estimated values not present in PDF text must remain flagged as estimated, never corroborated
    if axis_est_vals:
        est_nums = extract_numbers_and_years(" ".join(axis_est_vals))
        uncorroborated_est = [n for n in est_nums if not check_numerical_and_date_consistency(n, pdf_text)[0]]
        if uncorroborated_est:
            return {
                "status": "axis_estimated_values",
                "unverified_numbers": uncorroborated_est,
                "printed_values": printed_vals,
                "axis_estimated_values": axis_est_vals,
                "value_source": "axis_estimated",
            }

    if num_ok and date_ok:
        return {
            "status": "corroborated",
            "unverified_numbers": [],
            "printed_values": printed_vals,
            "axis_estimated_values": axis_est_vals,
            "value_source": "printed_direct",
        }
    return {
        "status": "visual_only_numbers",
        "unverified_numbers": missing,
        "printed_values": printed_vals,
        "axis_estimated_values": axis_est_vals,
        "value_source": "visual_only",
    }


def add_figure_evidence(state: AgentState, update: dict, mode: str) -> dict:
    query = state.get("query", "")
    paths = state.get("pdf_paths") or [state.get("pdf_path")]
    paths = list(dict.fromkeys(str(p) for p in paths if p and Path(p).suffix.lower() == ".pdf" and Path(p).is_file()))
    if not paths:
        return update

    context = figure_context(state)
    if not context:
        catalog = []
        for path in paths:
            try:
                catalog.extend(extract_pdf_figures(path))
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Figure index unavailable for %s (%s)", Path(path).name, type(exc).__name__)
        planner_req_fig = (state.get("document_schema") or {}).get("planner_requires_figure")
        context = _select(
            query,
            catalog,
            planner_requires_figure=planner_req_fig if isinstance(planner_req_fig, bool) else None,
        )
        for fig in context["figures"]:
            # Text-only agent citations identify the PDF by title. Duplicate titles need an exact figure-unit link.
            fig["unique_title"] = len({f["source_path"] for f in catalog if f["doc_id"] == fig["doc_id"]}) == 1
        if not context["explicit"] and not context["figures"]:
            return update
        # If the PDF has zero embedded raster/vector figures (`not catalog`) AND the retrieved text
        # units already contain the requested figure label/caption in plain text (e.g. text-rendered
        # "Figure 2: ..."), fall through to standard text-grounded synthesis instead of blocking.
        if context["status"] == "missing" and not catalog:
            req_nums = _NUMBERED.findall(_fold(query))
            unit_blob = _fold(" ".join(str(u.get("text") or "") for u in (update.get("source_units") or [])))
            if req_nums and all(n in _NUMBERED.findall(unit_blob) for n in req_nums):
                context = {**context, "explicit": False}
                return {
                    **update,
                    "document_schema": {**(update.get("document_schema") or {}), "figure_evidence": context},
                }
        for idx, original in enumerate(context["figures"]):
            fig = dict(original)
            try:
                fig["reference"] = figure_reference(fig, _tokens(query))
            except (KeyError, OSError, ValueError, RuntimeError):
                fig["reference"] = None
            if context["explicit"]:
                try:
                    png = render_pdf_figure(fig["source_path"], fig["figure_id"])
                    fig["reading"] = read_figure(png, query, mode)
                except (KeyError, OSError, ValueError, RuntimeError) as exc:
                    logger.warning("Figure reading unavailable (%s)", type(exc).__name__)
                    fig["reading"] = {"method": "unavailable", "text": ""}
                fig["cross_check"] = cross_check_figure_reading(fig)
            context["figures"][idx] = fig

    # Only original PDF text enters the quote verifier. OCR and model observations stay attributed.
    units = []
    from core.pdf_ingest import compute_file_sha256
    versions = {}
    selected_fig_ids = {fig["figure_id"] for fig in context["figures"]}
    for fig in context["figures"]:
        source_path = fig.get("source_path")
        if source_path and source_path not in versions:
            try:
                versions[source_path] = compute_file_sha256(source_path)
            except OSError:
                versions[source_path] = None
        fig_kind = str(fig.get("kind") or "").lower()
        fig_unit_type = "chart" if ("chart" in fig_kind or "plot" in fig_kind or "bar" in fig_kind) else "figure"
        for field in ("caption", "embedded_text"):
            text = (fig.get(field) or "").strip()[:1800]
            if text:
                bbox = fig.get("caption_bbox") if field == "caption" else fig["bbox"]
                ext_method = "figure_caption" if field == "caption" else "figure_embedded_text"
                conf = 0.95 if field == "caption" else 0.90
                unit = SourceUnit(
                    f'{fig["figure_id"]}:{field}',
                    text,
                    fig["doc_id"],
                    fig["page_no"],
                    list(bbox or fig["bbox"]),
                    unit_type=fig_unit_type,
                    source_path=fig["source_path"],
                    document_sha256=versions.get(source_path),
                    extraction_method=ext_method,
                    confidence=conf,
                    metadata={"figure_id": fig["figure_id"], "figure_field": field},
                )
                units.append({**unit.to_dict(), "figure_id": fig["figure_id"], "source_path": fig["source_path"]})
        if ref := fig.get("reference"):
            unit = SourceUnit(
                f'{fig["figure_id"]}:reference',
                ref["text"],
                fig["doc_id"],
                ref["page_no"],
                ref["bbox"],
                unit_type=fig_unit_type,
                source_path=fig["source_path"],
                document_sha256=versions.get(source_path),
                extraction_method="figure_reference",
                confidence=0.95,
                metadata={"figure_id": fig["figure_id"], "figure_field": "reference"},
            )
            units.append({**unit.to_dict(), "figure_id": fig["figure_id"], "source_path": fig["source_path"]})
    canon_unit_ids = {u["id"] for u in units}
    deduped_existing = [
        u for u in (update.get("source_units") or [])
        if isinstance(u, dict)
        and u.get("id") not in canon_unit_ids
        and u.get("figure_id") not in selected_fig_ids
    ]
    return {
        **update,
        "document_schema": {**(update.get("document_schema") or {}), "figure_evidence": context},
        "source_units": [*units, *deduped_existing],
        "reasoning_trace": [*(update.get("reasoning_trace") or []), {
            "agent": "reader", "action": "figure_reading", "status": context["status"],
            "figures": [{
                "figure_id": f["figure_id"],
                "page": f["page_no"],
                "method": (f.get("reading") or {}).get("method", "pdf_text"),
                "cross_check": (f.get("cross_check") or {}).get("status", "not_applicable"),
            } for f in context["figures"]],
        }],
    }


def _plain(text: str) -> str:
    # Escape opening '[' (never ']') so raw PDF citations like [149] never form LaTeX '\[149\]' display math.
    return re.sub(r"([\\\x60*_{}\[<>#!|])", r"\\\1", " ".join(text.split()))


def _clean_doc_display_name(doc_id: str) -> str:
    cleaned = re.sub(r"^(?:doc|gemini)_[0-9a-f]{6,}_", "", str(doc_id or "").strip(), flags=re.IGNORECASE)
    return cleaned or str(doc_id or "PDF")


def _is_redundant_ocr(ocr_text: str, embedded_text: str) -> bool:
    if not ocr_text or not embedded_text:
        return False
    ocr_toks = {w for w in re.findall(r"[a-z0-9]+", _fold(ocr_text)) if len(w) >= 2}
    emb_toks = {w for w in re.findall(r"[a-z0-9]+", _fold(embedded_text)) if len(w) >= 2}
    if not ocr_toks:
        return True
    return len(ocr_toks & emb_toks) / max(1, len(ocr_toks)) >= 0.65


def _synthesize_natural_visual_answer(
    query: str,
    figures: list[dict],
    spans: list[dict],
    cross_check_notes: list[str],
    answer_language: str | None = None,
    mode: str | None = None,
) -> str:
    """
    Synthesizes a clear, natural, reader-friendly answer in the user's language combining
    verified PDF text units (both body text and figure captions/labels) and pixel readings,
    using exact [k] citation numbers matching `build_citation_references(spans)`.
    Returns empty string in offline/CPU-only modes so deterministic fallback runs untouched.
    """
    from agents.agent5_writer.components.report_builder import citation_target_key
    from core.config import get_run_settings
    from utils.language import detect_language, normalize_language_code
    from utils.llm_client import llm_client

    settings = get_run_settings()
    target_mode = (mode or settings.get_inference_mode("summarizer") or "").lower()
    if target_mode in {"", "cpu", "cpu_min", "cpu_max", "local_cpu"}:
        return ""
    if not settings.GEMINI_API_KEY and not settings.REMOTE_INFERENCE_URL:
        return ""

    lang = normalize_language_code(answer_language) or detect_language(query, default="vi")
    refs = build_citation_references(spans)
    span_by_id = {s["id"]: s for s in spans if isinstance(s, dict) and s.get("id")}
    ref_by_target = {
        citation_target_key(span_by_id[r["evidence_id"]]): r["ref_id"]
        for r in refs
        if r.get("evidence_id") in span_by_id and citation_target_key(span_by_id[r["evidence_id"]]) is not None
    }

    source_lines: list[str] = []
    for sp in spans[:10]:
        t_key = citation_target_key(sp)
        ref_id = ref_by_target.get(t_key)
        marker = f"[{ref_id}]" if ref_id else ""
        quote = " ".join(str(sp.get("quote") or "").split())[:900]
        doc_label = _clean_doc_display_name(str(sp.get("doc_id") or ""))
        source_lines.append(f"{marker} ({doc_label}, trang {sp.get('page_no')}): {quote}")

    visual_lines: list[str] = []
    for fig in figures:
        label = fig.get("label") or f"Hình trang {fig.get('page_no')}"
        reading = fig.get("reading") or {}
        method = reading.get("method") or "pdf_text"
        r_text = " ".join(str(reading.get("text") or "").split())
        if r_text and method in {"vision", "geometry", "ocr"}:
            visual_lines.append(f"- {label} (trang {fig.get('page_no')}, nguồn đọc ảnh={method}): {r_text}")

    lang_name = "Tiếng Việt tự nhiên, rõ ràng, chuẩn học thuật" if lang == "vi" else "clear, natural academic English"
    system_instruction = (
        f"Bạn là trợ lý nghiên cứu khoa học. Hãy trả lời câu hỏi của người dùng bằng {lang_name}.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Trả lời TRỰC TIẾP, MẠCH LẠC, DỄ ĐỌC ngay từ câu đầu tiên; giải quyết ĐẦY ĐỦ tất cả các vế trong câu hỏi "
        "(kể cả phần hỏi về nội dung văn bản bài báo lẫn phần hỏi về chi tiết trong hình/biểu đồ).\n"
        "2. TUYỆT ĐỐI KHÔNG xuất các nhãn kỹ thuật thô như 'Chú thích:', 'Chữ trong hình:', 'Chữ nhận dạng từ ảnh (OCR):', "
        "KHÔNG chép nguyên đoạn tiếng Anh dài chưa dịch khi người dùng hỏi bằng tiếng Việt (hãy diễn đạt mượt mà sang tiếng Việt, "
        "chỉ giữ tên riêng/thuật ngữ chuẩn trong ngoặc khi cần thiết).\n"
        "3. Trình bày thoáng, dễ nhìn bằng gạch đầu dòng Markdown (`- **Ý chính:** ...`) khi câu hỏi có từ 2 ý trở lên.\n"
        "4. Chỉ dùng thông tin có trong [Đoạn nguồn PDF] và [Quan sát từ ảnh gốc]. Gắn đúng ký hiệu trích dẫn `[1]`, `[2]` "
        "cuối câu cho thông tin lấy từ [Đoạn nguồn PDF] (tuyệt đối không tự tạo số trích dẫn ngoài danh sách đã cho). "
        "Với chi tiết thị giác chỉ đọc được từ điểm ảnh (như quân bài, màu sắc, biểu tượng góc ảnh), nêu rõ là quan sát trên hình.\n"
        "5. Nếu có chi tiết quá nhỏ/mờ không đọc chắc chắn được từ cả chữ PDF lẫn quan sát ảnh, hãy nói thẳng một câu ngắn gọn thay vì đoán mò."
    )
    prompt = (
        f"Câu hỏi: {query}\n\n"
        "[Đoạn nguồn PDF đã xác thực]:\n"
        + ("\n".join(source_lines) if source_lines else "(Không có)")
        + "\n\n[Quan sát từ ảnh gốc]:\n"
        + ("\n".join(visual_lines) if visual_lines else "(Chỉ có văn bản PDF gốc)")
    )
    if cross_check_notes:
        prompt += "\n\n[Cảnh báo đối chiếu số liệu]:\n" + "\n".join(cross_check_notes)

    try:
        raw = llm_client.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.0,
            max_tokens=1400,
            json_mode=False,
            agent="summarizer",
        )
        cleaned = re.sub(r"^```(?:markdown|md|text)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I).strip()
        # Strip any accidental raw citation brackets [99] that aren't in allowed ref_ids
        allowed_ids = {int(r["ref_id"]) for r in refs if isinstance(r.get("ref_id"), int)}
        cleaned = re.sub(
            r"(?<!\\)\[(\d+)\](?!\()",
            lambda m: m.group(0) if int(m.group(1)) in allowed_ids else f"\\[{m.group(1)}]",
            cleaned,
        )
        if len(cleaned) >= 30:
            if cross_check_notes:
                cleaned += "\n\n" + "\n\n".join(f"> {note}" for note in cross_check_notes if note not in cleaned)
            return cleaned
    except Exception as exc:
        logger.warning("Natural visual synthesis skipped (%s); using structured fallback.", type(exc).__name__)
    return ""


def draft_visual_answer(state: AgentState, mode: str | None = None) -> dict:
    context = figure_context(state)
    blocks, claims, spans, cross_check_notes = [], [], [], []
    if context["status"] == "ambiguous":
        names = "\n".join(f"- {_plain(_clean_doc_display_name(name))}" for name in context["choices"])
        blocks.append(f"Bạn muốn xem hình nào? Hãy cho biết tên tài liệu, số hình hoặc trang.\n\n{names}")
    elif context["status"] == "missing":
        blocks.append("Chưa định vị được hình theo yêu cầu trong PDF đã chọn. Bạn có thể chỉ rõ số trang hoặc tên hình.")

    seen_unit_ids: set[str] = set()
    for fig in context["figures"]:
        label = fig.get("label") or ("Trang scan" if fig.get("kind") == "scan" else "Hình trong PDF")
        doc_display = _clean_doc_display_name(fig.get("doc_id", ""))
        heading = f'**{_plain(label)}** · {_plain(doc_display)} · trang {fig["page_no"]}'
        lines = [heading]
        embedded_raw = ""
        for unit in state.get("source_units") or []:
            if unit.get("figure_id") != fig["figure_id"]:
                continue
            uid_cur = str(unit.get("id") or "")
            if not uid_cur or uid_cur in seen_unit_ids:
                continue
            seen_unit_ids.add(uid_cur)
            span = EvidenceSpan(id=f'ev:{unit["id"]}', quote=unit["text"], source_unit_id=unit["id"],
                                doc_id=unit["doc_id"], page_no=unit["page_no"], bbox=unit["bbox"],
                                document_sha256=unit.get("document_sha256"), source_path=unit.get("source_path"))
            spans.append(span.to_dict())
            claims.append(AtomicClaim(id=f'claim:{unit["id"]}', text=unit["text"], evidence_ids=[span.id]).to_dict())
            if unit["id"].endswith(":embedded_text"):
                embedded_raw = unit["text"]
            prefix = "Chú thích" if unit["id"].endswith(":caption") else "Chữ trong hình"
            if unit["id"].endswith(":reference"):
                prefix = f'Tác giả giải thích ở trang {unit["page_no"]}'
            line = f'{prefix}: {_plain(unit["text"])}'
            if unit["id"].endswith(":reference"):
                lines.insert(1, line)
            else:
                lines.append(line)
        reading = fig.get("reading") or {}
        method = reading.get("method")
        prefix = {"ocr": "Chữ nhận dạng từ ảnh (OCR)", "vision": " Phân tích chi tiết hình ảnh",
                  "geometry": "So sánh trực tiếp trên ảnh"}.get(method)
        if prefix and reading.get("text"):
            if not (method == "ocr" and _is_redundant_ocr(reading["text"], embedded_raw)):
                line = f'{prefix.strip()}: {_plain(reading["text"])}'
                if method == "ocr" and fig.get("reference"):
                    lines.append(line)
                else:
                    lines.insert(1, line)
        cross_check = fig.get("cross_check") or {}
        if cross_check.get("status") == "entity_value_conflict" and cross_check.get("conflicts"):
            conflict_str = "; ".join(str(c) for c in cross_check["conflicts"][:6])
            warn_msg = (
                f"Cảnh báo mâu thuẫn nhãn–trị số trên hình: kết quả đọc ảnh ({_plain(conflict_str)}) "
                "bị đảo nhãn hoặc lệch với văn bản nguồn PDF — không dùng trị số bị đảo này làm kết luận."
            )
            cross_check_notes.append(warn_msg)
            lines.append(warn_msg)
        elif cross_check.get("status") in {"visual_only_numbers", "axis_estimated_values"} and cross_check.get("unverified_numbers"):
            unverified = ", ".join(str(n) for n in cross_check["unverified_numbers"][:8])
            note_msg = (
                f"Lưu ý đối chiếu ảnh–chữ: các giá trị ({_plain(unverified)}) chỉ đọc/ước lượng từ pixel ảnh, "
                "chưa có trong phần chữ gốc/chú thích PDF — vui lòng kiểm tra trực tiếp trên hình bên dưới."
            )
            cross_check_notes.append(note_msg)
            lines.append(note_msg)
        if method not in {"geometry", "vision"}:
            lines.append("Có thể đối chiếu ảnh gốc bên dưới. Những chi tiết đồ họa vượt quá phần chữ đọc được cần được kiểm tra trên hình.")
        blocks.append("\n\n".join(lines))

    # Include top retrieved body-text units ONLY on online multi-part (text + figure) queries
    from core.config import get_run_settings as _get_settings

    _eff_mode = (mode or _get_settings().get_inference_mode("summarizer") or "").lower()
    _is_online = _eff_mode not in {"", "cpu", "cpu_min", "cpu_max", "local_cpu"} and bool(
        _get_settings().GEMINI_API_KEY or _get_settings().REMOTE_INFERENCE_URL
    )
    _query_str = str(state.get("query") or "")
    _is_mixed_query = len(state.get("sub_queries") or []) >= 2 or bool(
        re.search(r"\b(?:và|so với|cùng với|đồng thời|ngoài ra|and|also|compared to|versus)\b", _query_str, re.IGNORECASE)
    )
    extra_span_ids: set[str] = set()
    if _is_online and _is_mixed_query and context["status"] == "matched" and context["figures"]:
        seen_quotes = {s["quote"] for s in spans}
        extra_text_units = 0
        for unit in state.get("source_units") or []:
            if extra_text_units >= 6:
                break
            if not isinstance(unit, dict) or unit.get("figure_id"):
                continue
            uid = str(unit.get("id") or "").strip()
            utext = str(unit.get("text") or "").strip()
            udoc = str(unit.get("doc_id") or "").strip()
            upage = unit.get("page_no")
            if not uid or uid in seen_unit_ids or not utext or not udoc or type(upage) is not int or utext in seen_quotes:
                continue
            seen_unit_ids.add(uid)
            seen_quotes.add(utext)
            span = EvidenceSpan(
                id=f"ev:{uid}",
                quote=utext,
                source_unit_id=uid,
                document_sha256=unit.get("document_sha256"), source_path=unit.get("source_path"),
                doc_id=udoc,
                page_no=upage,
                bbox=unit.get("bbox"),
            )
            spans.append(span.to_dict())
            claims.append(AtomicClaim(id=f"claim:{uid}", text=utext, evidence_ids=[span.id]).to_dict())
            extra_span_ids.add(span.id)
            extra_text_units += 1

    # Re-filter visual-only number disclaimers against any attached verified body-text spans so numbers
    # already present verbatim in cited PDF body text (`36.7 million`, `1,038,240`) are not falsely flagged.
    if cross_check_notes and extra_span_ids:
        all_verified_text = re.sub(
            r"(?<=\d),\s+(?=\d{3}\b)",
            ",",
            "\n".join(str(s.get("quote") or "") for s in spans),
        )
        refined_notes: list[str] = []
        for fig in context["figures"]:
            cc = fig.get("cross_check") or {}
            if cc.get("status") == "entity_value_conflict" and cc.get("conflicts"):
                conflict_str = "; ".join(str(c) for c in cc["conflicts"][:6])
                refined_notes.append(
                    f"Cảnh báo mâu thuẫn nhãn–trị số trên hình: kết quả đọc ảnh ({_plain(conflict_str)}) "
                    "bị đảo nhãn hoặc lệch với văn bản nguồn PDF — không dùng trị số bị đảo này làm kết luận."
                )
            elif cc.get("status") in {"visual_only_numbers", "axis_estimated_values"} and cc.get("unverified_numbers"):
                still_missing = [
                    str(n) for n in cc["unverified_numbers"][:8]
                    if not check_numerical_and_date_consistency(str(n), all_verified_text)[0]
                ]
                if still_missing:
                    refined_notes.append(
                        f"Lưu ý đối chiếu ảnh–chữ: các giá trị ({_plain(', '.join(still_missing))}) chỉ đọc/ước lượng từ pixel ảnh, "
                        "chưa có trong phần chữ gốc/chú thích PDF — vui lòng kiểm tra trực tiếp trên hình bên dưới."
                    )
        cross_check_notes = refined_notes

    synthesized = ""
    if context["status"] == "matched" and context["figures"]:
        synthesized = _synthesize_natural_visual_answer(
            query=_query_str,
            figures=context["figures"],
            spans=spans,
            cross_check_notes=cross_check_notes,
            answer_language=state.get("answer_language"),
            mode=mode,
        )
        if not synthesized and extra_span_ids:
            spans = [s for s in spans if s["id"] not in extra_span_ids]
            claims = [c for c in claims if not set(c.get("evidence_ids") or []).issubset(extra_span_ids)]

    final_answer = synthesized or "\n\n".join(blocks)
    try:
        from agents.agent3_summarizer.components.prose_style import sanitize_answer_prose

        final_answer = sanitize_answer_prose(final_answer)
    except Exception:
        num_loop_m = re.search(r"(\s*[+,;]\s*\d+(?:[.,]\d+)?)\1{4,}", final_answer)
        if num_loop_m:
            prefix = final_answer[: num_loop_m.start()].rstrip()
            if prefix.count("(") > prefix.count(")"):
                last_open = prefix.rfind("(")
                if last_open >= 10:
                    prefix = prefix[:last_open].rstrip()
            final_answer = prefix
    return {
        "answer": final_answer, "claims": claims, "evidence_spans": spans,
        "critic_action": "approve", "answer_status": "CLARIFICATION_NEEDED" if context["status"] == "ambiguous" else "FIGURE_RESPONSE",
        "reasoning_trace": [{"agent": "summarizer", "action": "summarized_figure_evidence", "natural_synthesis": bool(synthesized)}],
    }


def check_visual_answer(state: AgentState) -> dict:
    """Verify literal PDF claims against their exact source unit. Pixel interpretations remain separate."""
    from collections import defaultdict

    units_by_id: dict[str, list[dict]] = defaultdict(list)
    for u in state.get("source_units") or []:
        if isinstance(u, dict) and u.get("id"):
            units_by_id[u["id"]].append(u)
    spans = {s["id"]: s for s in state.get("evidence_spans") or []}
    verified, rejected = [], []
    for claim in state.get("claims") or []:
        span = spans.get(claim["evidence_ids"][0], {})
        candidates = units_by_id.get(span.get("source_unit_id"), [])
        supported = len(candidates) == 1 and any(
            unit.get("text") == claim["text"] == span.get("quote")
            and unit.get("document_sha256") == span.get("document_sha256")
            and unit.get("bbox") == span.get("bbox")
            and (unit.get("doc_id"), unit.get("page_no")) == (span.get("doc_id"), span.get("page_no"))
            for unit in candidates
        )
        verdict = {**claim, "status": "SUPPORT" if supported else "NOT_ENOUGH_INFO",
                   "reason": "Đã đối chiếu với văn bản trên trang nguồn của PDF." if supported else "Chưa xác nhận được đoạn chữ gốc."}
        (verified if supported else rejected).append(verdict)
    from core.schemas import resolve_verification_status

    v_status, v_summary = resolve_verification_status(
        supported_count=len(verified),
        contradicted_count=sum(1 for r in rejected if str(r.get("status") or "").upper() == "CONTRADICT"),
        insufficient_count=sum(1 for r in rejected if str(r.get("status") or "").upper() != "CONTRADICT"),
        evidence_gap_count=0,
        fact_check_label="support" if verified and not rejected else "not_enough_info",
        answer_status=state.get("answer_status"),
        visual_pixel_interpretation=bool(verified),
    )
    return {
        "fact_check_label": "support" if verified and not rejected else "not_enough_info",
        "verification_status": v_status.value,
        "verification_summary": v_summary,
        "verified_claims": verified, "rejected_claims": rejected, "evidence_gaps": [],
        "reasoning_trace": [
            {
                "agent": "fact_checker",
                "action": "checked_figure_source_text",
                "verified": len(verified),
                "verification_status": v_status.value,
            }
        ],
    }


def write_visual_answer(state: AgentState) -> dict:
    linked = {eid for claim in state.get("verified_claims") or [] for eid in claim.get("evidence_ids", [])}
    linked_spans = [s for s in state.get("evidence_spans") or [] if isinstance(s, dict) and s.get("id") in linked]
    spans_by_id = {s["id"]: s for s in linked_spans if s.get("id")}
    refs = build_citation_references(linked_spans)
    answer_body = state["answer"]
    ans_lang = str(state.get("answer_language") or "vi").strip().lower()
    is_en = ans_lang.startswith("en")
    context = figure_context(state) or {}
    figures_meta: list[dict] = []
    for f in context.get("figures") or []:
        if not isinstance(f, dict):
            continue
        reading = f.get("reading") if isinstance(f.get("reading"), dict) else {}
        cc = f.get("cross_check") if isinstance(f.get("cross_check"), dict) else {}
        figures_meta.append({
            "figure_id": f.get("figure_id"),
            "label": f.get("label") or ("Scanned page" if is_en else "Hình trong PDF"),
            "doc_id": f.get("doc_id") or "",
            "page_no": f.get("page_no"),
            "caption": str(f.get("caption") or "").strip()[:240],
            "source_path": f.get("source_path") or "",
            "reading_method": reading.get("method") or "pdf_text",
            "cross_check": cc.get("status") or "not_applicable",
        })

    parts: list[str] = []
    if figures_meta and context.get("status") == "matched" and not answer_body.lstrip().startswith("**"):
        banner_lines: list[str] = []
        for fm in figures_meta:
            lbl = _plain(str(fm.get("label") or "Figure"))
            doc_name = str(fm.get("doc_id") or "").replace("`", "").strip()
            pno = fm.get("page_no")
            cap = _plain(str(fm.get("caption") or ""))
            if cap and cap.lower().startswith(lbl.lower()):
                cap = cap[len(lbl):].lstrip(":. -–—").strip()
            page_txt = f"Page {pno}" if is_en else f"Trang {pno}"
            prefix_txt = "Extracted Figure" if is_en else "Hình ảnh trích xuất"
            line = f"> **{prefix_txt}:** {lbl} ({page_txt}, `{doc_name}`)"
            if cap:
                line += f" — *{cap[:180]}*"
            banner_lines.append(line)
        if banner_lines:
            parts.append("\n".join(banner_lines))

    parts.append(answer_body)

    if refs:
        inline_ids_order: list[int] = []
        for grp in re.findall(r"(?<!\\)\[(\d+(?:\s*,\s*\d+)*)\](?!\()", answer_body):
            for num_s in grp.split(","):
                if num_s.strip().isdigit():
                    num_i = int(num_s.strip())
                    if num_i not in inline_ids_order:
                        inline_ids_order.append(num_i)
        inline_ids = set(inline_ids_order)
        shown_refs = [r for r in refs if r.get("ref_id") in inline_ids] if inline_ids else list(refs)
        if not shown_refs:
            shown_refs = list(refs)

        # Renumber displayed figure references sequentially ([1], [2], ...) so users never see gaps like `[2], [3]` or `[7]`.
        id_remap: dict[int, int] = {}
        renumbered_refs: list[dict] = []
        for new_idx, r in enumerate(shown_refs, start=1):
            old_id = r.get("ref_id")
            if isinstance(old_id, int):
                id_remap[old_id] = new_idx
            r_copy = dict(r)
            r_copy["ref_id"] = new_idx
            renumbered_refs.append(r_copy)

        if id_remap and any(old != new for old, new in id_remap.items()):
            def _remap_group(m: re.Match) -> str:
                nums = [int(s.strip()) for s in m.group(1).split(",") if s.strip().isdigit()]
                mapped = [str(id_remap.get(n, n)) for n in nums]
                deduped = list(dict.fromkeys(mapped))
                return "[" + ", ".join(deduped) + "]"

            answer_body = re.sub(r"(?<!\\)\[(\d+(?:\s*,\s*\d+)*)\](?!\()", _remap_group, answer_body)
            parts[-1] = answer_body

        refs = renumbered_refs
        ref_heading = "### PDF Evidence References" if is_en else "### Nguồn trích dẫn PDF"
        ref_lines = [ref_heading]
        for r in renumbered_refs:
            rid = r.get("ref_id")
            ev_span = spans_by_id.get(r.get("evidence_id") or "", {})
            rdoc = str(r.get("document_id") or r.get("doc_id") or ev_span.get("doc_id") or "document").strip()
            rpage = r.get("page") or ev_span.get("page_no") or 1
            raw_quote = str(r.get("quote") or ev_span.get("quote") or ev_span.get("text") or "").strip()
            rquote = _plain(raw_quote)[:180]
            if len(raw_quote) > 180:
                rquote = rquote.rstrip(" .,;") + "..."
            page_lbl = f"Page {rpage}" if is_en else f"Trang {rpage}"
            if rquote:
                ref_lines.append(f'[{rid}] **{rdoc}** ({page_lbl}). *"{rquote}"*')
            else:
                ref_lines.append(f"[{rid}] **{rdoc}** ({page_lbl}).")
        parts.append("\n".join(ref_lines))

    report = "\n\n".join(p for p in parts if p)
    from core.schemas import resolve_verification_status

    verified_claims_list = state.get("verified_claims") or []
    rejected_claims_list = state.get("rejected_claims") or []
    v_status, v_summary = resolve_verification_status(
        supported_count=len(verified_claims_list),
        contradicted_count=sum(
            1 for r in rejected_claims_list
            if isinstance(r, dict) and str(r.get("status") or "").upper() == "CONTRADICT"
        ),
        insufficient_count=sum(
            1 for r in rejected_claims_list
            if isinstance(r, dict) and str(r.get("status") or "").upper() != "CONTRADICT"
        ),
        evidence_gap_count=len(state.get("evidence_gaps") or []),
        fact_check_label=state.get("fact_check_label"),
        answer_status=state.get("answer_status"),
        visual_pixel_interpretation=True,
    )
    # A verified caption does not establish the accuracy of a pixel interpretation.
    return {
        "answer": answer_body,
        "short_answer": answer_body,
        "final_report": report,
        "confidence": "low",
        "verification_status": v_status.value,
        "verification_summary": v_summary,
        "written_report_data": {
            "answer": answer_body,
            "short_answer": answer_body,
            "citation_renderer": "figure_report",
            "citation_references": refs,
            "references": refs,
            "figures": figures_meta,
            "verification_status": v_status.value,
            "verification_summary": v_summary,
        },
    }


_NON_VISUAL_STRUCTURED_QUERY_RE = re.compile(
    r"(?:\b(?:table|tab\.?|bảng|bang|theorem|thm\.?|định\s+lý|dinh\s+ly|proposition|lemma|corollary|"
    r"algorithm|alg\.?|thuật\s+toán|equation|eq\.?|formula|công\s+thức|phương\s+trình)\s*[A-Z]?\d+|\b(?:table|bảng)\b)",
    re.IGNORECASE,
)
_APPENDIX_FIG_LABEL_RE = re.compile(r"\b(?:fig(?:ure)?\.?|hình)\s*[A-Z]\d+", re.IGNORECASE)


def _illustrates_answer(figure: dict, spans: list, query_terms: set[str]) -> bool:
    label = (figure.get("label") or "").strip()
    # Never auto-attach unlabelled visual boxes / table borders (`label == ""`)
    if not label:
        return False
    is_appendix_fig = bool(_APPENDIX_FIG_LABEL_RE.search(label))
    doc_title_terms = _tokens(figure.get("doc_id") or "")
    caption_terms = _tokens((figure.get("caption") or "") + " " + (figure.get("embedded_text") or "")) - doc_title_terms
    number = _NUMBERED.findall(_fold(label))
    fig_page = figure.get("page_no")
    for span in spans:
        span_doc = str(span.get("doc_id") or "")
        fig_doc = str(figure["doc_id"] or "")
        doc_matches = (
            span_doc == fig_doc
            or (
                bool(figure.get("unique_title"))
                and bool(span_doc)
                and bool(re.fullmatch(rf"{re.escape(span_doc)}__[0-9a-f]{{8}}", fig_doc, re.IGNORECASE))
            )
        )
        if not doc_matches:
            continue
        if span.get("source_unit_id") in {f'{figure["figure_id"]}:{field}' for field in ("caption", "embedded_text")}:
            return True
        if not figure.get("unique_title"):
            continue
        quote = span.get("quote") or span.get("text") or ""
        if number and number[0] in _NUMBERED.findall(_fold(quote)):
            return True
        if is_appendix_fig:
            continue
        span_page = span.get("page_no")
        if isinstance(span_page, int) and isinstance(fig_page, int) and abs(span_page - fig_page) > 2:
            continue
        meaningful_overlap = (caption_terms & (query_terms - doc_title_terms) & _tokens(quote))
        if len(meaningful_overlap) >= 2:
            return True
    return False


def attach_answer_figures(state: AgentState, result: dict) -> dict:
    context = figure_context(state)
    if not context:
        return result
    figures = context["figures"]
    if not context["explicit"]:
        blocked_statuses = {"NOT_FOUND_IN_DOCUMENT", "CLARIFICATION_NEEDED", "INSUFFICIENT_EVIDENCE"}
        if state.get("answer_status") in blocked_statuses or result.get("answer_status") in blocked_statuses:
            return result
        query = state.get("query", "")
        folded_vis_q = re.sub(
            r"\b(?:mo|tinh|dien|loai|doi|tao|cau|trinh)\s+hinh\b|\bhinh\s+anh\b",
            " ",
            _fold(query),
        )
        if _NON_VISUAL_STRUCTURED_QUERY_RE.search(query) and not _VISUAL_UNAMBIGUOUS.search(folded_vis_q):
            return result
        terms = _tokens(query)
        for translation in expand_bilingual_tokens(query, set()):
            terms.update(_tokens(translation))
        spans = state.get("evidence_spans") or []
        figures = [f for f in figures if _illustrates_answer(f, spans, terms)][:1]
    if not figures:
        return result
    drift_note = ""
    try:
        from utils.number_drift import detect_number_drift

        drift = detect_number_drift(state.get("query", ""), state.get("evidence_spans") or [])
        if drift.get("has_drift"):
            src_n = ", ".join(drift.get("replaced_from_source") or [])
            qry_n = ", ".join(drift.get("added_in_query") or [])
            drift_note = f" (Lưu ý: số liệu trên hình gốc là {src_n}; lời giải bên dưới tính theo {qry_n}.)"
    except Exception:
        drift_note = ""

    attachments = []
    for f in figures:
        item = {key: f[key] for key in ("figure_id", "source_path", "page_no", "caption", "label", "bbox", "caption_bbox") if key in f}
        if drift_note:
            base_cap = item.get("caption") or item.get("label") or "Hình minh họa từ tài liệu gốc"
            item["caption"] = f"{base_cap}{drift_note}".strip()
        attachments.append(item)
    return {**result, "reasoning_trace": [*(result.get("reasoning_trace") or []),
                                          {"node": "writer_node", "action": "answer_figures", "figures": attachments}]}


_MATH_EQUATION_QUERY_RE = re.compile(
    r"(?:\b(?:equation|equations|eq\.?|formula|formulas|latex|loss\s+function|objective\s+function|"
    r"mathematical\s+expression|algorithm\s*[A-Z]?\d+|pseudocode|update\s+rules?|"
    r"theorem\s*[A-Z]?\d+|proposition\s*[A-Z]?\d+|lemma\s*[A-Z]?\d+|corollary\s*[A-Z]?\d+|io-?complexity)\b|"
    r"công\s+thức|phương\s+trình|biểu\s+thức|hàm\s+mất\s+mát|hàm\s+mục\s+tiêu|"
    r"định\s+lý\s*[A-Z]?\d+|mệnh\s+đề\s*[A-Z]?\d+|bổ\s+đề\s*[A-Z]?\d+|độ\s+phức\s+tạp|"
    r"thuật\s+toán\s*[A-Z]?\d+|quy\s+tắc\s+cập\s+nhật|các\s+bước\s+cập\s+nhật|mã\s+giả|p\s*\(\s*y\s*\|\s*x\s*\))",
    re.IGNORECASE,
)


def is_math_equation_query(query: str) -> bool:
    return bool(_MATH_EQUATION_QUERY_RE.search(query or ""))


def add_vision_equation_evidence(state: AgentState, update: dict, mode: str) -> dict:
    """
    When a math/equation query runs in a Vision-enabled mode (e.g., Hybrid with Gemini Vision),
    transcribes the exact typeset LaTeX equations from up to 2 relevant PDF pages into grounded
    `SourceUnit`s so broken PyMuPDF math glyphs (missing \\sum, \\prod, fraction bars) never
    corrupt mathematical answers. Strictly a no-op in local-only/offline modes.
    """
    from core.config import get_run_settings

    query = str(state.get("query") or "")
    if not is_math_equation_query(query):
        return update
    if _resolve_vision_provider(get_run_settings().FIGURE_VISION_PROVIDER, mode) != "gemini":
        return update

    schema = dict(update.get("document_schema") or state.get("document_schema") or {})
    if schema.get("vision_equations_done"):
        return update

    paths = state.get("pdf_paths") or ([state.get("pdf_path")] if state.get("pdf_path") else [])
    valid_paths = [str(p) for p in paths if isinstance(p, str) and p.strip() and Path(p).suffix.lower() == ".pdf" and Path(p).is_file()]
    if not valid_paths:
        return update

    # Map doc_id -> path and select up to 3 most relevant equation pages, guaranteeing per-clause
    # coverage when the query asks for multiple distinct formulas on different pages
    # (e.g., `q(x_t | x_{t-1})` on page 2 AND `L_simple(theta)` on page 5).
    path_by_stem = {Path(p).stem: p for p in valid_paths}
    units = list(update.get("source_units") or state.get("source_units") or [])
    page_scores: dict[tuple[str, str, int], float] = {}
    page_texts: dict[tuple[str, str, int], str] = {}
    q_terms = {w.lower() for w in re.findall(r"[A-Za-z0-9À-ỹ_]{3,}", query)}
    # Extract explicit math-symbol cues (including short variable/subscript names like `q(x_t`, `L_simple`, `alpha_N`)
    math_cues = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z](?:_[A-Za-z0-9{}]+|\([A-Za-z0-9_{}|,\s\\-]{1,24}\))", query)
    ]
    clause_chunks = [
        c.strip()
        for c in re.split(r"\b(?:và|and|đồng thời|cũng như|as well as)\b|[;,]", query, flags=re.IGNORECASE)
        if len(c.strip()) >= 8
    ]
    for rank, u in enumerate(units):
        if not isinstance(u, dict):
            continue
        pno = u.get("page_no")
        if type(pno) is not int or pno < 1:
            continue
        spath = str(u.get("source_path") or "")
        doc_id = str(u.get("doc_id") or "")
        if not spath or not Path(spath).is_file():
            spath = path_by_stem.get(doc_id) or valid_paths[0]
        if not doc_id:
            doc_id = Path(spath).stem
        utxt = str(u.get("text") or "").lower()
        overlap = sum(1 for t in q_terms if t in utxt)
        cue_hits = sum(2.5 for mc in math_cues if mc.split("(")[0].replace("{", "").replace("}", "") in utxt)
        eq_bonus = 4.0 if u.get("unit_type") == "equation" else (1.5 if any(sym in utxt for sym in ("=", "softmax", "√", "≈", "∝", "∇", "∂")) else 0.0)
        score = max(1.0, 6.0 - rank * 0.4) + overlap + cue_hits + eq_bonus
        key = (spath, doc_id, pno)
        page_scores[key] = max(page_scores.get(key, 0.0), score)
        page_texts[key] = (page_texts.get(key, "") + "\n" + utxt).strip()

    if not page_scores:
        return update

    ranked_pages = sorted(page_scores.items(), key=lambda kv: kv[1], reverse=True)
    target_pages: list[tuple[str, str, int]] = []
    if ranked_pages:
        target_pages.append(ranked_pages[0][0])

    # Per-clause coverage: pick the best matching page for each distinct query clause (up to 3 total)
    if len(clause_chunks) >= 2 and len(ranked_pages) >= 2:
        for cl in clause_chunks:
            cl_terms = {w.lower() for w in re.findall(r"[A-Za-z0-9À-ỹ_]{3,}", cl)}
            cl_math = [tok.lower().replace("{", "").replace("}", "") for tok in re.findall(r"[A-Za-z]_[A-Za-z0-9{}]+", cl)]
            if not (cl_terms or cl_math):
                continue
            best_cl_key = None
            best_cl_score = 0.0
            for key, ptxt in page_texts.items():
                s_cl = sum(1.0 for t in cl_terms if t in ptxt) + sum(3.0 for m in cl_math if m in ptxt or m.replace("_", "") in ptxt)
                if s_cl > best_cl_score and any(sym in ptxt for sym in ("=", "≈", "∝", "√", "∂", "∇", "equation", "eq.")):
                    best_cl_score = s_cl
                    best_cl_key = key
            if best_cl_key and best_cl_key not in target_pages and len(target_pages) < 3:
                target_pages.append(best_cl_key)

    for key, _ in ranked_pages:
        if len(target_pages) >= 3:
            break
        if key not in target_pages:
            target_pages.append(key)

    import fitz

    # If fewer than 3 target pages are selected, check whether the immediately adjacent page
    # (p0 - 1 or p0 + 1) of the top equation hit also contains explicit equation cues (multi-page derivations).
    if len(target_pages) < 3 and target_pages:
        sp0, d0, p0 = target_pages[0]
        try:
            with fitz.open(sp0) as _doc:
                for neighbor in (p0 + 1, p0 - 1):
                    if len(target_pages) >= 3:
                        break
                    if 1 <= neighbor <= len(_doc) and (sp0, d0, neighbor) not in target_pages:
                        nxt_txt = (_doc[neighbor - 1].get_text("text") or "")
                        nxt_l = nxt_txt.lower()
                        if (
                            any(k in nxt_txt for k in ("=", "≈", "∝", "MultiHead", "softmax", "Lsimple", "∂", "∇"))
                            and (len(target_pages) == 1 or sum(1 for t in q_terms if t in nxt_l) >= 2)
                        ):
                            target_pages.append((sp0, d0, neighbor))
        except Exception:
            pass

    new_units: list[dict] = []
    scanned_pages: list[int] = []
    for spath, doc_id, pno in target_pages[:3]:
        try:
            with fitz.open(spath) as doc:
                if pno < 1 or pno > len(doc):
                    continue
                page = doc[pno - 1]
                png = page.get_pixmap(dpi=150).tobytes("png")
            eqs = read_page_equations_latex(png, query, mode)
            scanned_pages.append(pno)
            for idx, eq in enumerate(eqs, 1):
                ltx = eq["latex"]
                name = eq.get("name") or f"Equation {idx}"
                eq_num = eq.get("equation_number") or ""
                symbols = eq.get("symbols") or ""
                header = f"{name} {eq_num}".strip()
                eq_text = f"{header}: $${ltx}$$"
                if symbols:
                    eq_text += f" ({symbols})"
                su = SourceUnit(
                    id=f"vis_eq_{doc_id}_p{pno}_{idx}",
                    text=eq_text,
                    doc_id=doc_id,
                    page_no=pno,
                    unit_type="equation",
                    source_path=spath,
                    extraction_method="equation_latex_ocr",
                    confidence=0.82,
                    metadata={
                        "latex": ltx,
                        "equation_number": eq_num,
                        "equation_name": name,
                        "extraction_method": "equation_latex_ocr",
                        "engine": eq.get("engine", ""),
                    },
                )
                new_units.append(su.to_dict())
        except Exception as exc:
            logger.warning("Vision equation transcription skipped for p%s (%s)", pno, type(exc).__name__)

    schema["vision_equations_done"] = True
    schema["vision_equations_pages"] = scanned_pages
    if not new_units:
        return {**update, "document_schema": schema}

    return {
        **update,
        "document_schema": schema,
        "source_units": [*new_units, *units],
        "reasoning_trace": [
            *(update.get("reasoning_trace") or []),
            {
                "agent": "reader",
                "action": "vision_equation_reading",
                "pages": scanned_pages,
                "equations_extracted": len(new_units),
            },
        ],
    }


def add_vision_scanned_page_evidence(state: AgentState, update: dict, mode: str) -> dict:
    """
    When Vision is enabled for the active mode (e.g., Hybrid / Gemini with `FIGURE_VISION_PROVIDER=auto`)
    and the retrieved pages are image-only scans with garbled OCR (such as English-only WinRT OCR on
    Vietnamese/math scanned PDFs) or explicitly targeted scanned pages (`trang X` / `page X`),
    transcribes up to 3 targeted scanned pages cleanly via Gemini Vision (automatically resolving
    magazine/book printed-page offsets like PDF p12 -> printed p10 => printed p12 = PDF p14)
    and replaces the corrupted OCR units on those pages. Strictly a no-op on native-text PDFs
    and in offline/local-only modes.
    """
    from agents.agent1_retrieval.tools.semantic_pipeline import extract_explicit_page_targets
    from core.config import get_run_settings

    if _resolve_vision_provider(get_run_settings().FIGURE_VISION_PROVIDER, mode) != "gemini":
        return update

    schema = dict(update.get("document_schema") or state.get("document_schema") or {})
    if schema.get("vision_scan_pages_done"):
        return update

    paths = state.get("pdf_paths") or ([state.get("pdf_path")] if state.get("pdf_path") else [])
    valid_paths = [
        str(p) for p in paths
        if isinstance(p, str) and p.strip() and Path(p).suffix.lower() == ".pdf" and Path(p).is_file()
    ]
    if not valid_paths:
        return update

    query = str(state.get("resolved_query") or state.get("query") or "")
    explicit_pages = extract_explicit_page_targets(query)
    units = list(update.get("source_units") or state.get("source_units") or [])
    path_by_stem = {Path(p).stem: p for p in valid_paths}

    # Collect candidate scanned pages that either were explicitly requested or carry garbled OCR
    candidate_pages: list[tuple[int, str, str, int]] = []  # (priority, spath, doc_id, pno)
    seen_page_keys: set[tuple[str, int]] = set()

    def _add_candidate(priority: int, spath: str, doc_id: str, pno: int) -> None:
        if type(pno) is not int or pno < 1:
            return
        pk = (spath, pno)
        if pk in seen_page_keys:
            return
        seen_page_keys.add(pk)
        candidate_pages.append((priority, spath, doc_id, pno))

    for u in units:
        if not isinstance(u, dict):
            continue
        pno = u.get("page_no")
        if type(pno) is not int or pno < 1:
            continue
        spath = str(u.get("source_path") or "")
        doc_id = str(u.get("doc_id") or "")
        if not spath or not Path(spath).is_file():
            spath = path_by_stem.get(doc_id) or valid_paths[0]
        if not doc_id:
            doc_id = Path(spath).stem
        txt = str(u.get("text") or "")
        u_type = str(u.get("unit_type") or "").lower()
        method = str(u.get("extraction_method") or "").lower()
        conf = float(u.get("confidence") if isinstance(u.get("confidence"), (int, float)) else 0.9)
        is_ocr_unit = u_type == "ocr_scan" or method.startswith("ocr_") or method == "equation_ocr_regex"
        if pno in explicit_pages:
            _add_candidate(3, spath, doc_id, pno)
        elif is_ocr_unit and (is_garbled_ocr_text(txt) or conf <= 0.55):
            _add_candidate(2, spath, doc_id, pno)

    if explicit_pages and not candidate_pages:
        default_path = valid_paths[0]
        default_doc = next((str(u.get("doc_id") or "") for u in units if isinstance(u, dict) and u.get("doc_id")), "") or Path(default_path).stem
        for ep in sorted(explicit_pages)[:2]:
            _add_candidate(3, default_path, default_doc, ep)

    if not candidate_pages:
        return update

    candidate_pages.sort(key=lambda item: (-item[0], item[3]))
    import fitz

    # Filter strictly to genuine image-only/scanned PDF pages (< 40 native text chars)
    scanned_queue: list[tuple[str, str, int]] = []
    doc_page_counts: dict[str, int] = {}
    for _, spath, doc_id, pno in candidate_pages:
        if len(scanned_queue) >= 2:
            break
        try:
            with fitz.open(spath) as doc:
                doc_page_counts[spath] = len(doc)
                if 1 <= pno <= len(doc) and len((doc[pno - 1].get_text("text") or "").strip()) < 40:
                    scanned_queue.append((spath, doc_id, pno))
        except Exception:
            continue

    if not scanned_queue:
        return update

    new_units: list[dict] = []
    replaced_pages: set[tuple[str, int]] = set()
    transcribed_pages: list[int] = []
    printed_match_units: list[dict] = []

    idx = 0
    while idx < len(scanned_queue) and len(transcribed_pages) < 3:
        spath, doc_id, pno = scanned_queue[idx]
        idx += 1
        try:
            with fitz.open(spath) as doc:
                total_p = len(doc)
                if pno < 1 or pno > total_p:
                    continue
                if len((doc[pno - 1].get_text("text") or "").strip()) >= 40:
                    continue
                png = doc[pno - 1].get_pixmap(dpi=150).tobytes("png")
            res = read_scanned_page_vision(png, query, mode)
            trans = str(res.get("transcription") or "").strip()
            if not trans:
                continue
            printed_raw = str(res.get("printed_page") or "").strip()
            header_prefix = f"[Trang PDF {pno}" + (f" | Trang in {printed_raw}" if printed_raw else "") + "]\n"
            su = SourceUnit(
                id=f"vis_scan_{doc_id}_p{pno}",
                text=header_prefix + trans,
                doc_id=doc_id,
                page_no=pno,
                unit_type="ocr_scan",
                source_path=spath,
                extraction_method="figure_vision",
                confidence=0.92,
                metadata={
                    "extraction_method": "figure_vision",
                    "printed_page": printed_raw,
                    "engine": str(res.get("engine") or ""),
                },
            ).to_dict()
            transcribed_pages.append(pno)
            replaced_pages.add((doc_id, pno))

            printed_int = int(printed_raw) if printed_raw.isdigit() else None
            if printed_int is not None and printed_int in explicit_pages:
                printed_match_units.append(su)
            else:
                new_units.append(su)

            # Auto-resolve printed-page cover offset (e.g. PDF p12 prints "10" => printed p12 is PDF p14)
            if (
                printed_int is not None
                and pno in explicit_pages
                and printed_int != pno
                and abs(pno - printed_int) <= 12
                and len(scanned_queue) < 3
            ):
                offset_pdf_pno = pno + (pno - printed_int)
                if (
                    1 <= offset_pdf_pno <= total_p
                    and (spath, offset_pdf_pno) not in {(s, p) for s, _, p in scanned_queue}
                ):
                    scanned_queue.append((spath, doc_id, offset_pdf_pno))
        except Exception as exc:
            logger.warning("Vision scanned-page transcription skipped for p%s (%s)", pno, type(exc).__name__)

    schema["vision_scan_pages_done"] = True
    schema["vision_scan_pages"] = transcribed_pages
    if not (printed_match_units or new_units):
        return {**update, "document_schema": schema}

    # Drop corrupted WinRT/regex OCR units for pages we just cleanly transcribed via Vision
    cleaned_existing = [
        u for u in units
        if not (
            isinstance(u, dict)
            and (str(u.get("doc_id") or ""), u.get("page_no")) in replaced_pages
            and (
                str(u.get("unit_type") or "").lower() == "ocr_scan"
                or str(u.get("extraction_method") or "").lower() in {"ocr_windows_winrt", "equation_ocr_regex", "ocr_fallback"}
            )
        )
    ]
    # Also drop garbled OCR units from unrelated pages when explicit target pages succeeded cleanly
    if explicit_pages and (printed_match_units or new_units):
        cleaned_existing = [
            u for u in cleaned_existing
            if not (
                isinstance(u, dict)
                and u.get("page_no") not in set(transcribed_pages)
                and is_garbled_ocr_text(str(u.get("text") or ""))
            )
        ]

    ordered_new = [*printed_match_units, *new_units]
    return {
        **update,
        "document_schema": schema,
        "source_units": [*ordered_new, *cleaned_existing],
        "reasoning_trace": [
            *(update.get("reasoning_trace") or []),
            {
                "agent": "reader",
                "action": "vision_scan_reading",
                "pages": transcribed_pages,
                "units_transcribed": len(ordered_new),
            },
        ],
    }
