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
