"""Standalone tests for column-aware PDF layout parsing and boilerplate filtering."""

from __future__ import annotations

import fitz

from agents.agent2_reader.tools.pdf_parser import (
    is_boilerplate,
    parse_pdf_document,
    sort_blocks_column_aware,
)


def test_sort_blocks_two_column_with_header_and_footer():
    page_width = 600.0
    # Deliberately out of reading order (right column before left, footer before header)
    blocks = [
        (320, 200, 560, 250, "Right col top", 1, 0),
        (40, 220, 270, 270, "Left col top", 2, 0),
        (40, 740, 560, 780, "Full span footer acknowledgment across page", 3, 0),
        (40, 40, 560, 100, "Full span paper title across columns", 4, 0),
        (320, 320, 560, 370, "Right col bottom", 5, 0),
        (40, 330, 270, 380, "Left col bottom", 6, 0),
    ]
    sorted_blocks = sort_blocks_column_aware(blocks, page_width)
    texts = [b[4] for b in sorted_blocks]
    assert texts == [
        "Full span paper title across columns",
        "Left col top",
        "Left col bottom",
        "Right col top",
        "Right col bottom",
        "Full span footer acknowledgment across page",
    ]


def test_sort_blocks_single_column_orders_by_y():
    blocks = [
        (50, 300, 400, 340, "Third paragraph", 1, 0),
        (50, 100, 400, 140, "First paragraph", 2, 0),
        (50, 200, 400, 240, "Second paragraph", 3, 0),
    ]
    sorted_blocks = sort_blocks_column_aware(blocks, page_width=600.0)
    assert [b[4] for b in sorted_blocks] == [
        "First paragraph",
        "Second paragraph",
        "Third paragraph",
    ]


def test_is_boilerplate_positives_and_negatives():
    assert is_boilerplate("Chúng tôi sử dụng cookie để đảm bảo quyền riêng tư của bạn.")
    assert is_boilerplate("Từ chối\nĐồng ý tất cả")
    assert is_boilerplate("https://arxiv.org/abs/1706.03762")
    assert is_boilerplate("3/15")
    assert is_boilerplate("14:30 12/05/2026")

    assert not is_boilerplate("The Transformer relies entirely on self-attention mechanisms.")
    assert not is_boilerplate("Bảng 1 trình bày kết quả BLEU trên tập WMT 2014.")


def test_parse_pdf_document_markdown_and_missing(tmp_path):
    md_file = tmp_path / "notes.md"
    md_file.write_text(
        "Paragraph one explains the architecture.\n\nParagraph two reports BLEU 28.4.",
        encoding="utf-8",
    )
    schema, units = parse_pdf_document(str(md_file))
    assert schema["total_units"] == 2
    assert [u.text for u in units] == [
        "Paragraph one explains the architecture.",
        "Paragraph two reports BLEU 28.4.",
    ]
    assert units[0].character_offset == 0
    assert units[1].character_offset == len(units[0].text) + 2

    missing_schema, missing_units = parse_pdf_document(str(tmp_path / "does_not_exist.pdf"))
    assert missing_schema["error"] == "File not found"
    assert missing_units == []


def test_parse_pdf_document_two_column_synthetic_pdf_and_blank_scan_page(tmp_path):
    pdf_path = tmp_path / "two_col_and_scan.pdf"
    doc = fitz.open()

    # Page 1: 2-column academic page with title
    p1 = doc.new_page(width=600, height=800)
    p1.insert_textbox(fitz.Rect(40, 40, 560, 90), "SYNTHETIC TWO-COLUMN PAPER TITLE", fontsize=14)
    p1.insert_textbox(fitz.Rect(40, 140, 270, 260), "Left column section one discusses retrieval accuracy and latency.", fontsize=11)
    p1.insert_textbox(fitz.Rect(320, 140, 560, 260), "Right column section two discusses citation provenance verification.", fontsize=11)
    p1.insert_textbox(fitz.Rect(40, 300, 270, 420), "Left column continuation explains multi-document deduplication.", fontsize=11)

    # Page 2: image-only scanned page (>10% area image, zero digital text)
    p2 = doc.new_page(width=600, height=800)
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), 0)
    p2.insert_image(fitz.Rect(50, 50, 550, 750), pixmap=pix)

    # Page 3: empty blank page (0 blocks, 0 images -> is_simple precedes has_text_layer)
    doc.new_page(width=600, height=800)
    doc.save(str(pdf_path))
    doc.close()

    schema, units = parse_pdf_document(str(pdf_path))
    assert schema["parse_status"] == "SUCCESS"
    assert schema["total_pages"] == 3
    assert schema["pages"][0]["has_text_layer"] is True
    assert schema["pages"][1]["has_text_layer"] is False
    assert schema["pages"][1]["image_area_ratio"] > 0.1
    assert schema["pages"][1]["layout_type"] == "scanned_image"
    assert schema["pages"][2]["has_text_layer"] is False
    assert schema["pages"][2]["layout_type"] == "simple"

    joined = " | ".join(u.text for u in units)
    assert "Left column continuation" in joined
    assert "Right column section two" in joined
    assert joined.index("Left column continuation") < joined.index("Right column section two")
