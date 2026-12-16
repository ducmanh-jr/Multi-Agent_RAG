"""Standalone tests for 6-mode Reader agents and Vietnamese text sanitization."""

from __future__ import annotations

from agents.agent2_reader.node import build_source_units_from_chunks
from modes.cpu_max.reader import CPUMaxReaderAgent, clean_source_text
from modes.cpu_min.reader import CPUMinReaderAgent, sanitize_unit_text
from modes.gemini.reader import GeminiReaderAgent
from modes.gpu_finetune.reader import GPUFinetuneReaderAgent
from modes.gpu_max.reader import GPUMaxReaderAgent


def test_clean_source_text_fixes_vietnamese_glued_words_and_preserves_code():
    raw = (
        "_ThủĐô_ đưa tin<br/>trênĐường phố và báoĐiện tử tại http://localhost:8080/api/v1 "
        "với tệp nginx.conf dùng proxy_pass và hàm generateHosts."
    )
    cleaned = clean_source_text(raw)
    assert "Thủ Đô" in cleaned
    assert "trên Đường" in cleaned
    assert "báo Điện tử" in cleaned
    assert "<br" not in cleaned
    assert "http://localhost:8080/api/v1" in cleaned
    assert "nginx.conf" in cleaned
    assert "proxy_pass" in cleaned
    assert "generateHosts" in cleaned


def test_sanitize_unit_text_strips_html_tags():
    raw = "Header<br>Value <b>bold</b>   end"
    assert sanitize_unit_text(raw) == "Header Value bold end"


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


def test_all_offline_mode_readers_run_on_chunks_and_gpu_finetune_fallback(monkeypatch, tmp_path):
    sample_txt = tmp_path / "sample.md"
    sample_txt.write_text("| Model | BLEU |\n| --- | --- |\n| Transformer | 28.4 |", encoding="utf-8")

    state = {
        "pdf_path": str(sample_txt),
        "pdf_paths": [str(sample_txt)],
        "retrieved_docs": [
            {"doc_id": "sample", "page_no": 1, "text": "Transformer<br>achieves 28.4 BLEU on Table 2."}
        ],
    }

    cpu_min_res = CPUMinReaderAgent().run(state)
    cpu_max_res = CPUMaxReaderAgent().run(state)
    gemini_res = GeminiReaderAgent().run(state)
    gpu_max_res = GPUMaxReaderAgent().run(state)

    for res in (cpu_min_res, cpu_max_res, gemini_res, gpu_max_res):
        assert res["processing_status"] == "SUCCESS"
        assert len(res["source_units"]) >= 1

    assert "<br>" not in cpu_min_res["source_units"][0]["text"]
    assert "<br>" not in cpu_max_res["source_units"][0]["text"]

    # Force offline fallback in GPUFinetuneReaderAgent (no remote worker needed)
    gpu_ft = GPUFinetuneReaderAgent()
    monkeypatch.setattr(gpu_ft.settings, "REMOTE_INFERENCE_URL", "")
    gpu_ft_res = gpu_ft.run(state)
    assert gpu_ft_res["processing_status"] == "SUCCESS"
    assert any("LayoutLMv3 Extracted Table" in u["text"] for u in gpu_ft_res["source_units"])
