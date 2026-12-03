"""Tests for ported figure extraction, booktabs tables, and equation/vision guardrails."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

_MAIN_DIR = Path(__file__).resolve().parents[1]
if str(_MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_MAIN_DIR))

VASWANI_PDF = _MAIN_DIR / "uploads" / "Vaswani_2017_Attention.pdf"


@pytest.mark.skipif(not VASWANI_PDF.exists(), reason="Vaswani_2017_Attention.pdf fixture not present")
def test_pdf_figures_extract_and_render_vaswani():
    from core.pdf_figures import extract_pdf_figures, render_pdf_figure

    figures = extract_pdf_figures(str(VASWANI_PDF))
    assert len(figures) >= 2
    labels = [f.get("label", "") for f in figures]
    assert any("Figure 1" in lbl for lbl in labels)
    assert any("Figure 2" in lbl for lbl in labels)

    png = render_pdf_figure(str(VASWANI_PDF), figures[0]["figure_id"])
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 1000


@pytest.mark.skipif(not VASWANI_PDF.exists(), reason="Vaswani_2017_Attention.pdf fixture not present")
def test_extract_table_or_equations_tool_includes_booktabs():
    from core.tools import extract_table_or_equations_tool

    md_p8 = extract_table_or_equations_tool(str(VASWANI_PDF), page_number=8)
    assert "| " in md_p8
    assert "BLEU" in md_p8


def test_figure_reader_blocks_gemini_outside_gemini_mode():
    from core.figure_reader import _resolve_vision_provider, read_page_equations_latex

    for blocked_mode in ("cpu_min", "cpu_max", "gpu_finetune", "gpu_max", "hybrid"):
        assert _resolve_vision_provider("gemini", blocked_mode) == ""
        assert read_page_equations_latex(b"\x89PNG\r\n\x1a\n" + b"0" * 32, "eq", mode=blocked_mode) == []


@pytest.mark.skipif(not VASWANI_PDF.exists(), reason="Vaswani_2017_Attention.pdf fixture not present")
def test_figure_qa_context_and_no_false_positive_anh_huong():
    from core.figure_qa import add_figure_evidence, figure_context

    state_fig = {
        "query": "Giải thích Figure 1 trong bài báo",
        "pdf_path": str(VASWANI_PDF),
        "retrieved_docs": [],
    }
    enriched = add_figure_evidence(state_fig, {"source_units": [], "document_schema": {}}, "gpu_finetune")
    assert figure_context(enriched).get("explicit") is True
    assert len(enriched.get("source_units") or []) >= 1
    assert any(u.get("figure_id") for u in enriched["source_units"])

    state_nonfig = {
        "query": "Ảnh hưởng của learning rate đến độ chính xác",
        "pdf_path": str(VASWANI_PDF),
        "retrieved_docs": [],
    }
    enriched_nonfig = add_figure_evidence(state_nonfig, {"source_units": [], "document_schema": {}}, "gpu_finetune")
    assert bool(figure_context(enriched_nonfig).get("explicit")) is False


@pytest.mark.skipif(not VASWANI_PDF.exists(), reason="Vaswani_2017_Attention.pdf fixture not present")
def test_api_document_figure_endpoint():
    from fastapi.testclient import TestClient
    from api.app import app
    from core import db
    from core.pdf_figures import extract_pdf_figures

    client = TestClient(app)
    r404 = client.get("/api/documents/nonexistent-doc-id/figures/fig-000000000000000000000000-p1-f1")
    assert r404.status_code == 404

    figs = extract_pdf_figures(str(VASWANI_PDF))
    fig_id = figs[0]["figure_id"]
    doc_id = "test-vaswani-fig-doc"
    db.save_document(doc_id, "Vaswani_2017_Attention.pdf", str(VASWANI_PDF), "pdf", 15, 0)
    try:
        r200 = client.get(f"/api/documents/{doc_id}/figures/{fig_id}")
        assert r200.status_code == 200
        assert r200.headers.get("content-type") == "image/png"
        assert r200.content.startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        db.delete_document(doc_id)


@pytest.mark.skipif(not VASWANI_PDF.exists(), reason="Vaswani_2017_Attention.pdf fixture not present")
def test_pin_answer_figures_and_answer_figures():
    from core.figure_qa import add_figure_evidence, attach_answer_figures, write_visual_answer
    from api.figures import answer_figures, pin_answer_figures

    st = {
        "query": "Giải thích Figure 2",
        "pdf_path": str(VASWANI_PDF),
        "retrieved_docs": [],
        "answer": "Figure 2 shows Scaled Dot-Product Attention.",
        "evidence_spans": [],
        "verified_claims": [{"text": "Figure 2", "status": "SUPPORT"}],
    }
    up = add_figure_evidence(st, {"source_units": [], "document_schema": {}}, "gpu_finetune")
    st.update(up)
    written = attach_answer_figures(st, write_visual_answer(st))
    trace = written.get("reasoning_trace", [])
    docs = [{"id": "doc-vaswani-1", "path": str(VASWANI_PDF), "name": "Vaswani_2017_Attention.pdf"}]
    pin_answer_figures(trace, docs, [str(VASWANI_PDF)])
    figs = answer_figures(trace)
    assert len(figs) >= 1
    assert figs[0]["document_id"] == "doc-vaswani-1"
    assert figs[0]["image_url"].startswith("/api/documents/doc-vaswani-1/figures/")
    assert isinstance(figs[0].get("bbox"), list) and len(figs[0]["bbox"]) == 4


def test_citation_audit_runs_on_writer_output():
    from core.citation_audit import get_citation_audit, write_with_citation_audit

    state = {
        "query": "What is BLEU score?",
        "verified_claims": [{"claim_text": "The Transformer achieves 28.4 BLEU on WMT 2014.", "status": "SUPPORT"}],
        "rejected_claims": [],
        "evidence_spans": [
            {
                "id": "ev_1",
                "doc_id": "doc_1",
                "page_no": 8,
                "quote": "The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German translation task.",
            }
        ],
        "source_units": [
            {
                "id": "u_1",
                "doc_id": "doc_1",
                "page_no": 8,
                "text": "The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German translation task.",
            }
        ],
    }

    def _dummy_writer(_st):
        return {
            "final_report": "The Transformer achieves 28.4 BLEU on WMT 2014 [1].",
            "reasoning_trace": [],
        }

    out = write_with_citation_audit(state, _dummy_writer)
    audit = get_citation_audit(out.get("reasoning_trace", []))
    assert isinstance(audit, dict)
    assert "final_report" in out


def test_gpu_finetune_writer_adapts_format_naturally():
    from modes.gpu_finetune.writer import GPUFinetuneWriterAgent

    writer = GPUFinetuneWriterAgent()
    base_state = {
        "answer": "Cơ chế Scaled Dot-Product Attention tính trọng số bằng softmax(QK^T / sqrt(d_k))V [1].",
        "verified_claims": [{"claim_text": "Scaled Dot-Product Attention computes softmax(QK^T / sqrt(d_k))V.", "status": "SUPPORT"}],
        "rejected_claims": [],
        "evidence_spans": [{"id": "ev_1", "doc_id": "Vaswani_2017_Attention.pdf", "page_no": 4, "quote": "Scaled Dot-Product Attention"}],
        "retrieved_docs": [{"doc_id": "Vaswani_2017_Attention.pdf", "page_no": 4, "text": "Scaled Dot-Product Attention"}],
    }

    # Normal direct question -> natural prose, NOT wrapped in "# Báo cáo Nghiên cứu"
    out_direct = writer.run({**base_state, "query": "Scaled Dot-Product Attention tính như thế nào?"})
    assert "Báo cáo Nghiên cứu:" not in out_direct["final_report"]
    assert "softmax(QK^T / sqrt(d_k))V" in out_direct["final_report"]

    # Summary question -> structured academic report
    out_summary = writer.run({**base_state, "query": "Hãy tóm tắt bài báo Attention Is All You Need"})
    assert "Báo cáo Nghiên cứu:" in out_summary["final_report"]


def test_gpu_finetune_sanitize_decimal_year_and_filtered_footer():
    from modes.gpu_finetune.summarizer import _sanitize_answer_prose
    from modes.gpu_finetune.writer import GPUFinetuneWriterAgent

    cleaned = _sanitize_answer_prose("EM đạt 43.\n\n5 trên WMT\n\n2014.")
    assert "43.5" in cleaned
    assert "WMT 2014" in cleaned

    writer = GPUFinetuneWriterAgent()
    out = writer.run(
        {
            "query": "Chỉ nêu đáp án: số heads?",
            "answer": "Mô hình base sử dụng 8 attention heads [2].",
            "verified_claims": [{"claim_text": "8 attention heads", "status": "SUPPORT"}],
            "rejected_claims": [],
            "evidence_spans": [
                {"id": "ev_1", "doc_id": "doc1", "page_no": 1, "quote": "Unused intro"},
                {"id": "ev_2", "doc_id": "doc1", "page_no": 9, "quote": "Table 3 rows (A) h=8"},
            ],
            "retrieved_docs": [],
        }
    )
    rep = out["final_report"]
    assert "[2]" in rep
    assert "Table 3 rows (A) h=8" in rep
    assert "Unused intro" not in rep


def test_figure_geometry_bar_chart_tallest_and_shortest():
    import fitz
    from core.figure_geometry import read_bar_comparison

    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    # Draw crisp dark X-axis and Y-axis
    page.draw_line((40, 40), (40, 250), color=(0, 0, 0), width=2)
    page.draw_line((40, 250), (350, 250), color=(0, 0, 0), width=2)
    # Draw 3 uniformly spaced upright bars (bar 2 is tallest, bar 3 is shortest)
    page.draw_rect(fitz.Rect(70, 150, 110, 249), color=(0.2, 0.4, 0.8), fill=(0.2, 0.4, 0.8))
    page.draw_rect(fitz.Rect(160, 70, 200, 249), color=(0.2, 0.4, 0.8), fill=(0.2, 0.4, 0.8))
    page.draw_rect(fitz.Rect(250, 195, 290, 249), color=(0.2, 0.4, 0.8), fill=(0.2, 0.4, 0.8))
    png = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()

    tallest = read_bar_comparison(png, "Which bar is tallest?")
    shortest = read_bar_comparison(png, "Cột nào thấp nhất?")
    assert "bar 2" in tallest.lower()
    assert "cột thứ 3" in shortest.lower()


def test_scanned_equation_page_ocr_and_gemini_blocked():
    import fitz
    from core.figure_reader import read_figure, read_page_equations_latex

    doc = fitz.open()
    page = doc.new_page(width=500, height=200)
    page.insert_text((40, 90), "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V", fontsize=16)
    png = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()

    # In gpu_finetune mode, Gemini Vision equation extraction must remain blocked
    assert read_page_equations_latex(png, "Write the equation", mode="gpu_finetune") == []
    # Local OCR fallback on the rendered PNG must still work cleanly without crashing
    ocr_res = read_figure(png, "What equation is shown?", mode="gpu_finetune")
    assert isinstance(ocr_res, dict)
    assert ocr_res.get("method") in ("ocr", "unavailable")


def test_prose_style_forces_vietnamese_for_pdf_input():
    from agents.agent3_summarizer.components.prose_style import build_adaptive_generation_prompt

    sys_p, user_p, _max_tok, is_vi = build_adaptive_generation_prompt(
        "What are the main advantages of Multi-Head Attention?",
        "[1] Multi-head attention allows the model to jointly attend...",
        force_vietnamese=True,
    )
    assert is_vi is True
    assert "TIẾNG VIỆT" in user_p
    assert "Bắt đầu câu trả lời bằng tiếng Việt" in user_p
    assert "Trợ lý AI" in sys_p


def test_run_status_exposes_partial_answer_while_processing(monkeypatch):
    from api import app as api_app

    sample_processing = {
        "run_id": "run_stream_1",
        "session_id": "sess_1",
        "question": "Test streaming",
        "status": "processing",
        "final_report": "Đoạn trả lời tạm thời...",
        "reasoning_trace": [],
        "steps_completed": ["retriever", "summarizer"],
        "sources_used": [],
    }
    monkeypatch.setattr(api_app.db, "get_run", lambda _rid: dict(sample_processing))
    res_proc = api_app.get_run_status("run_stream_1")
    assert res_proc["status"] == "processing"
    assert res_proc["partial_answer"] == "Đoạn trả lời tạm thời..."

    sample_done = {**sample_processing, "status": "completed", "final_report": "Báo cáo hoàn chỉnh"}
    monkeypatch.setattr(api_app.db, "get_run", lambda _rid: dict(sample_done))
    res_done = api_app.get_run_status("run_stream_1")
    assert res_done["status"] == "completed"
    assert res_done["partial_answer"] is None
    assert res_done["final_report"] == "Báo cáo hoàn chỉnh"


def test_prose_style_strips_critic_feedback_leak_and_truncated_citation():
    from agents.agent3_summarizer.components.prose_style import sanitize_answer_prose

    raw = (
        "Góp ý cần sửa: Critique: The proposed answer contains unsupported claims.\n\n"
        "Mô hình big Transformer đạt 28.4 BLEU trên WMT 2014 EN-DE [1].\n\n"
        "Trích dẫn [1]: (Trang 8"
    )
    cleaned = sanitize_answer_prose(raw)
    assert "Góp ý cần sửa" not in cleaned
    assert "Critique:" not in cleaned
    assert "28.4 BLEU" in cleaned
    assert not cleaned.endswith("(Trang 8")


def test_domain_guard_accepts_english_to_german_for_en_de_query():
    from utils.domain_guard import check_out_of_domain

    is_ood, _reason = check_out_of_domain(
        "What BLEU score does the big Transformer achieve on WMT 2014 EN-DE?",
        [
            {
                "doc_id": "doc_vaswani",
                "text": "On the WMT 2014 English-to-German translation task, the big Transformer achieves 28.4 BLEU.",
            }
        ],
    )
    assert is_ood is False


def test_session_reload_preserves_answer_figures(monkeypatch):
    from api import routes_sessions

    sample_run = {
        "id": "run_fig_1",
        "document_id": "doc_vaswani",
        "reasoning_trace": [
            {
                "node": "writer_node",
                "action": "answer_figures",
                "figures": [
                    {
                        "document_id": "doc_vaswani",
                        "figure_id": "fig-bdfaa68d8984f0dc02beaca5-p3-f1",
                        "page": 3,
                        "label": "Figure 1",
                        "caption": "Transformer architecture",
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr(routes_sessions.db, "get_session", lambda sid: {"id": sid, "title": "Test"})
    monkeypatch.setattr(routes_sessions.db, "get_session_runs", lambda _sid: [dict(sample_run)])
    monkeypatch.setattr(
        routes_sessions.db,
        "list_documents",
        lambda: [{"id": "doc_vaswani", "path": str(VASWANI_PDF)}],
    )
    res = routes_sessions.get_chat_session("sess_1")
    assert len(res["runs"]) == 1
    assert len(res["runs"][0]["figures"]) == 1
    assert res["runs"][0]["figures"][0]["label"] == "Figure 1"


def test_scanned_pdf_ocr_cache_and_figure_attachment(tmp_path: Path):
    import fitz
    from core.tools import load_or_parse_selected_pdf
    from core.figure_qa import attach_answer_figures

    pdf_path = tmp_path / "scanned_math.pdf"
    # Create a pure-image scanned PDF page (0 digital text, 1 rendered image)
    tmp_doc = fitz.open()
    p0 = tmp_doc.new_page(width=600, height=300)
    p0.insert_text((40, 80), "Thi du 3. Cay sao cham hai bo AB, AC va coc K cach 1m va 8m.", fontsize=16)
    p0.draw_rect(fitz.Rect(60, 120, 260, 240), color=(0, 0, 0), width=2)
    pix = p0.get_pixmap(dpi=150)
    tmp_doc.close()

    scan_doc = fitz.open()
    sp = scan_doc.new_page(width=600, height=300)
    sp.insert_image(sp.rect, pixmap=pix)
    scan_doc.save(str(pdf_path))
    scan_doc.close()

    chunks = load_or_parse_selected_pdf(str(pdf_path))
    assert isinstance(chunks, list)
    if chunks:
        assert chunks[0]["page_no"] == 1
        assert (tmp_path / "scanned_math.pdf.ocr_cache.json").exists()

    # Verify attach_answer_figures attaches the scanned page when user asks for "hinh ve"
    from core.figure_qa import add_figure_evidence

    st = {
        "query": "Giải Thí dụ 3 và đưa ảnh hình vẽ ra",
        "pdf_path": str(pdf_path),
        "retrieved_docs": [{"source_path": str(pdf_path), "doc_id": "scanned_math", "page_no": 1}],
        "evidence_spans": [{"doc_id": "scanned_math", "page_no": 1, "quote": "Thi du 3"}],
    }
    st.update(add_figure_evidence(st, {"source_units": [], "document_schema": {}}, "gpu_finetune"))
    attached = attach_answer_figures(
        st,
        {"answer": "Chiều dài ngắn nhất là 5 sqrt(5) m.", "reasoning_trace": []},
    )
    events = [e for e in attached.get("reasoning_trace", []) if e.get("action") == "answer_figures"]
    assert len(events) == 1
    assert events[0]["figures"][0]["page_no"] == 1


def test_number_drift_detector_and_scanned_diagram_crop():
    import fitz
    from utils.number_drift import detect_number_drift
    from agents.agent3_summarizer.components.prose_style import build_adaptive_generation_prompt
    from core.pdf_figures import _detect_scanned_diagram_box

    src = (
        "Một nhà địa chất học ở tại điểm A trên sa mạc muốn đến điểm B cách A một khoảng 70km. "
        "Vận tốc trên sa mạc 30km/h, đường nhựa song song cách 10km có vận tốc 50km/h, thời gian tối đa 2h."
    )
    q_same = "Nhà địa chất ở điểm A trên sa mạc muốn đến điểm B cách A 70km, sa mạc 30km/h, đường nhựa cách 10km vận tốc 50km/h trong 2h."
    q_diff = "Nhà địa chất ở điểm A trên sa mạc muốn đến điểm B cách A 90km, sa mạc 30km/h, đường nhựa cách 10km vận tốc 50km/h trong 2h."

    no_drift = detect_number_drift(q_same, [{"text": src}])
    assert no_drift["has_drift"] is False

    # Ordinal labels like "Thí dụ 2" on a multi-problem page must NOT false-trigger number drift
    multi_src = (
        "Thí dụ 1. Hai vị trí A và B cách nhau 615m... đáp án 780m, x ≈ 96m. "
        "Thí dụ 2. Có hai chiếc cọc cao 10 m và 30 m đặt tại A và B, khoảng cách giữa hai cọc bằng 24 m."
    )
    q_ex2 = "Thí dụ 2. Có hai chiếc cọc cao 10 m và 30 m đặt tại A và B, khoảng cách 24 m."
    assert detect_number_drift(q_ex2, [{"text": multi_src}])["has_drift"] is False

    drift = detect_number_drift(q_diff, [{"text": src}])
    assert drift["has_drift"] is True
    assert any("90" in x for x in drift["added_in_query"])
    assert any("70" in x for x in drift["replaced_from_source"])

    _sys, user_p, max_tok, _vi = build_adaptive_generation_prompt(q_diff, f"[1] {src}", force_vietnamese=True, number_drift=drift)
    assert "LƯU Ý LỆCH SỐ LIỆU" in user_p
    assert "70" in user_p and "90" in user_p
    assert max_tok >= 560

    # Verify _detect_scanned_diagram_box crops a blue geometry diagram rather than the whole page
    doc = fitz.open()
    p = doc.new_page(width=600, height=800)
    p.draw_rect(fitz.Rect(150, 220, 450, 360), color=(0.0, 0.3, 0.8), width=2)
    p.draw_line((150, 360), (220, 220), color=(0.0, 0.3, 0.8), width=2)
    cropped = _detect_scanned_diagram_box(p, p.rect)
    doc.close()
    assert cropped is not None
    assert cropped.get_area() < 0.5 * (600 * 800)
