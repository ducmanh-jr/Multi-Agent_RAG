"""TASK 005 Phase 5A — Shared Writer & Reader Consolidation Tests across all 6 modes."""

from __future__ import annotations

from unittest.mock import patch
import pytest

from core.model_gateway import OFFICIAL_EXECUTION_MODES
from modes.registry import get_agent_class


def _sample_state() -> dict:
    return {
        "query": "What is LoRA accuracy?",
        "answer": "LoRA achieves 92.5% accuracy on the benchmark [1].",
        "verified_claims": [
            {"claim_id": "c1", "text": "LoRA achieves 92.5% accuracy on the benchmark.", "status": "SUPPORT"}
        ],
        "rejected_claims": [],
        "retrieved_docs": [
            {"id": "d1", "doc_id": "lora_paper", "page_no": 2, "text": "LoRA <br> achieves 92.5% accuracy on the benchmark."},
            {"id": "d2", "doc_id": "lora_paper", "page_no": 2, "text": "Duplicate text? No, second chunk with details."},
        ],
        "evidence_spans": [
            {"id": "s1", "source_unit_id": "d1", "doc_id": "lora_paper", "page_no": 2, "quote": "LoRA achieves 92.5% accuracy"}
        ],
        "evidence_status": "FOUND",
        "processing_status": "SUCCESS",
    }


@pytest.mark.parametrize("mode", sorted(OFFICIAL_EXECUTION_MODES))
def test_phase5a_all_6_mode_writers_produce_valid_report(mode: str):
    """All 6 mode Writer adapters compile valid reports via shared core while preserving mode metadata."""
    writer = get_agent_class("writer", mode)()
    state = _sample_state()
    if mode == "hybrid":
        with patch("modes.hybrid.writer.probe_all_capabilities", return_value={"gpu_finetune": {"online": False}, "gpu_max": {"online": False}}):
            out = writer.run(state)
    else:
        out = writer.run(state)

    assert isinstance(out.get("final_report"), str) and len(out["final_report"]) > 50
    assert isinstance(out.get("written_report_data"), dict)
    assert out.get("reasoning_trace")
    if mode == "cpu_min":
        assert out["written_report_data"].get("engine") == "CPU_Min_Extractive"
    elif mode == "gemini":
        assert out["written_report_data"].get("engine") == "Gemini_Cloud_Agentic"
    elif mode == "hybrid":
        assert str(out["written_report_data"].get("engine", "")).startswith("Hybrid_")


def test_phase5a_gpu_finetune_writer_honest_refusal_fast_path_preserved():
    """gpu_finetune Writer must preserve its honest-refusal fast-path when NOT_FOUND."""
    writer = get_agent_class("writer", "gpu_finetune")()
    out = writer.run({
        "query": "Unrelated question?",
        "answer": "Thông tin này hoàn toàn không được đề cập trong tài liệu.",
        "verified_claims": [],
        "rejected_claims": [],
        "retrieved_docs": [],
        "evidence_spans": [],
        "evidence_status": "NOT_FOUND",
    })
    assert "HONEST_REFUSAL" in out["final_report"]
    assert out["citations"] == []


@pytest.mark.parametrize("mode", sorted(OFFICIAL_EXECUTION_MODES))
def test_phase5a_all_6_mode_readers_build_deduped_source_units(mode: str):
    """All 6 mode Reader adapters build SourceUnits via shared core while preserving mode-specific behavior."""
    reader = get_agent_class("reader", mode)()
    state = _sample_state()
    if mode == "hybrid":
        with patch("modes.hybrid.reader.probe_all_capabilities", return_value={"gpu_finetune": {"online": False}, "gpu_max": {"online": False}}):
            out = reader.run(state)
    else:
        out = reader.run(state)

    units = out.get("source_units", [])
    assert len(units) == 2
    assert out.get("processing_status") == "SUCCESS"
    assert out.get("reasoning_trace")
    if mode == "cpu_min":
        # cpu_min sanitizes <br> tags
        assert "<br>" not in units[0]["text"]
        assert out["document_schema"].get("engine") == "Sanitized_SourceUnit_Pipeline"
    if mode == "gpu_finetune":
        assert "extracted_tables" in out
