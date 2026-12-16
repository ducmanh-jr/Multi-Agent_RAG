"""Standalone tests for LaTeX booktabs extraction and table/equation tool."""

from __future__ import annotations

import fitz

from core.pdf_booktabs import extract_booktabs_tables_from_page
from core.tools import extract_table_or_equations_tool


def _draw_synthetic_booktabs_pdf(pdf_path):
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)

    # Three horizontal booktabs rules (toprule, midrule, bottomrule) with NO vertical lines
    for y in (118, 145, 200):
        page.draw_line(fitz.Point(60, y), fitz.Point(480, y), color=(0, 0, 0), width=1.0)

    # Header row
    page.insert_text((70, 136), "Model", fontsize=10)
    page.insert_text((230, 136), "EN-DE", fontsize=10)
    page.insert_text((370, 136), "EN-FR", fontsize=10)

    # Body rows
    page.insert_text((70, 165), "Baseline", fontsize=10)
    page.insert_text((230, 165), "25.2", fontsize=10)
    page.insert_text((370, 165), "39.8", fontsize=10)

    page.insert_text((70, 188), "Transformer", fontsize=10)
    page.insert_text((230, 188), "28.4", fontsize=10)
    page.insert_text((370, 188), "41.8", fontsize=10)

    doc.save(str(pdf_path))
    doc.close()


def test_extract_booktabs_tables_from_synthetic_pdf(tmp_path):
    pdf_path = tmp_path / "booktabs_sample.pdf"
    _draw_synthetic_booktabs_pdf(pdf_path)

    doc = fitz.open(str(pdf_path))
    try:
        tables = extract_booktabs_tables_from_page(doc[0], fitz.Matrix(1, 1))
    finally:
        doc.close()

    assert len(tables) == 1
    _bbox, rows = tables[0]
    assert len(rows) == 3
    assert rows[0] == ["Model", "EN-DE", "EN-FR"]
    assert rows[1] == ["Baseline", "25.2", "39.8"]
    assert rows[2] == ["Transformer", "28.4", "41.8"]

    md = extract_table_or_equations_tool(str(pdf_path), page_number=1)
    assert "| Model | EN-DE | EN-FR |" in md
    assert "| Transformer | 28.4 | 41.8 |" in md


def test_extract_table_tool_handles_markdown_and_invalid_page(tmp_path):
    md_path = tmp_path / "table.md"
    md_path.write_text("| Metric | Score |\n| --- | --- |\n| MacroF1 | 0.85 |", encoding="utf-8")
    out = extract_table_or_equations_tool(str(md_path), page_number=1)
    assert "### Bảng (Trang 1)" in out
    assert "| MacroF1 | 0.85 |" in out

    pdf_path = tmp_path / "one_page.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    oob = extract_table_or_equations_tool(str(pdf_path), page_number=99)
    assert "ngoài phạm vi" in oob
