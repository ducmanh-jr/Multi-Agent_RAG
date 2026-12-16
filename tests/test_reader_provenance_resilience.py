"""Standalone tests for ReaderAgent multi-source deduplication and partial-failure resilience."""

from __future__ import annotations

import agents.agent2_reader.node as reader_node
from agents.agent2_reader.node import ReaderAgent
from agents.agent2_reader.tools.pdf_parser import parse_pdf_document


def test_reader_agent_deduplicates_identical_text_preserving_all_provenance(tmp_path):
    doc_a = tmp_path / "paper_alpha.txt"
    doc_b = tmp_path / "paper_beta.txt"
    shared_text = "Multi-head attention allows the model to jointly attend to information from different subspaces."
    doc_a.write_text(f"{shared_text}\n\nUnique passage in alpha.", encoding="utf-8")
    doc_b.write_text(f"Unique passage in beta.\n\n{shared_text}", encoding="utf-8")

    agent = ReaderAgent()
    result = agent.run(
        {
            "pdf_path": str(doc_a),
            "pdf_paths": [str(doc_a), str(doc_b)],
            "retrieved_docs": [
                {"doc_id": "retrieved_corpus_doc", "page_no": 4, "text": shared_text}
            ],
        }
    )

    assert result["processing_status"] == "SUCCESS"
    assert result["error_code"] is None

    matching = [u for u in result["source_units"] if u["text"] == shared_text]
    assert len(matching) == 1
    prov_docs = {p["doc_id"] for p in matching[0]["provenance"]}
    assert prov_docs == {"paper_alpha", "paper_beta", "retrieved_corpus_doc"}


def test_reader_agent_partial_failure_keeps_valid_sources(monkeypatch, tmp_path):
    valid_doc = tmp_path / "valid_report.txt"
    valid_doc.write_text("Valid technical evidence block from surviving document.", encoding="utf-8")
    corrupted_pdf = tmp_path / "corrupted.pdf"
    corrupted_pdf.write_bytes(b"NOT_A_REAL_PDF_HEADER")

    real_parse = parse_pdf_document

    def _mock_parse(path: str):
        if path.endswith("corrupted.pdf"):
            raise RuntimeError("Simulated parser exception for corrupted PDF")
        return real_parse(path)

    monkeypatch.setattr(reader_node, "parse_pdf_document", _mock_parse)

    agent = ReaderAgent()
    result = agent.run(
        {
            "pdf_path": str(valid_doc),
            "pdf_paths": [str(valid_doc), str(corrupted_pdf)],
            "retrieved_docs": [],
        }
    )

    assert result["processing_status"] == "SUCCESS"
    assert result["error_stage"] == "reader"
    assert result["error_code"] == "PARTIAL_EXTRACTION_FAILURE"
    assert "corrupted.pdf" in (result["error_message"] or "")
    assert len(result["source_units"]) == 1
    assert "Valid technical evidence block" in result["source_units"][0]["text"]


def test_reader_agent_total_failure_sets_extraction_failed(monkeypatch, tmp_path):
    corrupted_pdf = tmp_path / "broken_only.pdf"
    corrupted_pdf.write_bytes(b"%PDF-broken-content")

    def _always_fail(_path: str):
        raise RuntimeError("Corrupted PDF stream")

    monkeypatch.setattr(reader_node, "parse_pdf_document", _always_fail)

    agent = ReaderAgent()
    result = agent.run(
        {
            "pdf_path": str(corrupted_pdf),
            "pdf_paths": [str(corrupted_pdf)],
            "retrieved_docs": [],
        }
    )

    assert result["processing_status"] == "EXTRACTION_FAILED"
    assert result["error_stage"] == "reader"
    assert result["error_code"] == "PDF_EXTRACTION_FAILED"
    assert result["source_units"] == []


def test_parse_pdf_document_corrupted_pdf_returns_parsing_failed_schema(tmp_path):
    corrupted_pdf = tmp_path / "corrupted_direct.pdf"
    corrupted_pdf.write_bytes(b"%PDF-corrupted-bytes-cannot-open")

    schema, units = parse_pdf_document(str(corrupted_pdf))
    assert schema["parse_status"] == "PARSING_FAILED"
    assert "Corrupted or unreadable PDF" in schema["error"]
    assert units == []
