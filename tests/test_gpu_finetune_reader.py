"""Standalone tests for GPUFinetuneReaderAgent and shared SourceUnit chunk builder."""

from __future__ import annotations

from agents.agent2_reader.node import build_source_units_from_chunks
from modes.gpu_finetune.reader import GPUFinetuneReaderAgent
import modes.gpu_finetune.reader as gpu_ft_mod


def test_build_source_units_from_chunks_limit_and_offsets():
    chunks = [
        {"doc_id": "d1", "page_no": 2, "text": "Alpha"},
        {"doc_id": "d1", "page_no": 5, "text": "Beta"},
        {"doc_id": "d1", "page_no": 7, "text": "Gamma"},
    ]
    units, pages, offset = build_source_units_from_chunks(chunks, limit=2)
    assert len(units) == 2
    assert pages == {2, 5}
    assert units[0]["character_offset"] == 0
    assert units[1]["character_offset"] == len("Alpha") + 1
    assert offset == len("Alpha") + 1 + len("Beta") + 1


def test_gpu_finetune_reader_enforces_14_chunk_limit(monkeypatch):
    chunks = [
        {"doc_id": "paper", "page_no": (i % 5) + 1, "text": f"Ranked chunk number {i}"}
        for i in range(20)
    ]
    agent = GPUFinetuneReaderAgent()
    monkeypatch.setattr(agent.settings, "REMOTE_INFERENCE_URL", "")
    res = agent.run({"pdf_path": None, "retrieved_docs": chunks})

    assert res["processing_status"] == "SUCCESS"
    assert len(res["source_units"]) == 14


def test_gpu_finetune_reader_local_table_fallback(monkeypatch, tmp_path):
    sample_md = tmp_path / "sample.md"
    sample_md.write_text("| Model | BLEU |\n| --- | --- |\n| Transformer | 28.4 |", encoding="utf-8")

    state = {
        "pdf_path": str(sample_md),
        "retrieved_docs": [
            {"doc_id": "sample", "page_no": 1, "text": "Transformer achieves 28.4 BLEU in Table 2."}
        ],
    }

    agent = GPUFinetuneReaderAgent()
    monkeypatch.setattr(agent.settings, "REMOTE_INFERENCE_URL", "")
    res = agent.run(state)

    assert res["processing_status"] == "SUCCESS"
    assert len(res["extracted_tables"]) == 1
    assert any("[LayoutLMv3 Extracted Table]" in u["text"] for u in res["source_units"])


def test_gpu_finetune_reader_uses_remote_layout_when_available(monkeypatch, tmp_path):
    sample_pdf = tmp_path / "paper.md"
    sample_pdf.write_text("dummy", encoding="utf-8")

    class _MockResp:
        status_code = 200

        def json(self):
            return {
                "extracted_tables": [(2, "| Model | F1 |\n| --- | --- |\n| LayoutLMv3 | 0.91 |")],
                "document_schema": {"source": "layoutlmv3_remote", "total_pages": 4},
            }

    captured = {}

    def _mock_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return _MockResp()

    agent = GPUFinetuneReaderAgent()
    monkeypatch.setattr(agent.settings, "REMOTE_INFERENCE_URL", "https://worker.example.trycloudflare.com")
    monkeypatch.setattr(gpu_ft_mod.llm_client.http_client, "post", _mock_post)

    res = agent.run(
        {
            "pdf_path": str(sample_pdf),
            "retrieved_docs": [{"doc_id": "paper", "page_no": 2, "text": "Layout evaluation results."}],
        }
    )

    assert captured["url"].endswith("/api/reader/layout")
    assert captured["json"]["pdf_path"] == "paper.md"
    assert captured["json"]["pages"] == [2]
    assert res["processing_status"] == "SUCCESS"
    assert res["document_schema"]["source"] == "layoutlmv3_remote"
    assert any("LayoutLMv3 Extracted Table" in u["text"] and "0.91" in u["text"] for u in res["source_units"])
