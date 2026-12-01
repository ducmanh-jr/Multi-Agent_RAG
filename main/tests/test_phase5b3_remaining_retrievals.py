"""Phase 5B.3 regression tests for hybrid, gpu_max, and gpu_finetune retrieval adapters."""

from __future__ import annotations

from unittest.mock import patch

from core.state import create_initial_state
from modes.gpu_finetune.retrieval import GPUFinetuneRetrievalAgent
from modes.gpu_max.retrieval import GPUMaxRetrievalAgent
from modes.hybrid.retrieval import HybridRetrievalAgent


SAMPLE_PDF_CHUNKS = [
    {
        "chunk_id": "c_p1_1",
        "text": "Attention Is All You Need introduces the Transformer architecture with multi-head self-attention.",
        "page_no": 1,
        "section_title": "Introduction",
        "source_file": "paper.pdf",
    },
    {
        "chunk_id": "c_p2_1",
        "text": "Table 1 reports BLEU score 28.4 on WMT 2014 English-to-German translation.",
        "page_no": 2,
        "section_title": "Results",
        "source_file": "paper.pdf",
    },
]


def test_hybrid_retrieval_parity_and_seen_merge(tmp_path):
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    agent = HybridRetrievalAgent()
    state = create_initial_state(
        query="What BLEU score is reported in Table 1?",
        pdf_path=str(pdf_file),
    )
    state["sub_queries"] = ["BLEU score Table 1"]
    state["required_entities"] = ["BLEU", "Table 1"]
    state["seen_chunks"] = ["existing_seen_chunk"]

    with patch("modes.hybrid.retrieval.load_or_parse_selected_pdf", return_value=list(SAMPLE_PDF_CHUNKS)), patch(
        "modes.hybrid.retrieval.llm_client.call_kaggle_specialist", side_effect=RuntimeError("remote down")
    ):
        res = agent.run(state)

    assert len(res["retrieved_docs"]) >= 1
    assert any("28.4" in d["text"] for d in res["retrieved_docs"])
    seen_ids = {d.get("id") or d.get("chunk_id") or d.get("doc_id") for d in res["seen_chunks"]}
    assert "existing_seen_chunk" in seen_ids
    assert any(cid in seen_ids for cid in ["c_p1_1", "c_p2_1"])


def test_gpu_max_retrieval_parity_and_entity_boost(tmp_path):
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    agent = GPUMaxRetrievalAgent()
    state = create_initial_state(
        query="Transformer multi-head self-attention",
        pdf_path=str(pdf_file),
    )
    state["sub_queries"] = ["Transformer self-attention"]
    state["required_entities"] = ["Transformer"]

    with patch("modes.gpu_max.retrieval.load_or_parse_selected_pdf", return_value=list(SAMPLE_PDF_CHUNKS)), patch(
        "modes.gpu_max.retrieval.llm_client.call_kaggle_specialist", side_effect=RuntimeError("remote down")
    ):
        res = agent.run(state)

    assert len(res["retrieved_docs"]) >= 1
    assert "Transformer" in res["retrieved_docs"][0]["text"]
    assert res["seen_chunks"]


def test_gpu_finetune_retrieval_out_of_bounds_page_and_valid_retrieval(tmp_path):
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    agent = GPUFinetuneRetrievalAgent()

    # 1. Out-of-bounds page must still short-circuit honestly
    oob_state = create_initial_state(
        query="Tóm tắt trang 99 của tài liệu",
        pdf_path=str(pdf_file),
    )
    with patch("modes.gpu_finetune.retrieval.load_or_parse_selected_pdf", return_value=list(SAMPLE_PDF_CHUNKS)), patch(
        "modes.gpu_finetune.retrieval.llm_client.call_kaggle_specialist", side_effect=RuntimeError("remote down")
    ):
        oob_res = agent.run(oob_state)

    assert oob_res["evidence_status"] == "NOT_FOUND"
    assert oob_res["answer_status"] == "NOT_FOUND_IN_DOCUMENT"
    assert oob_res["retrieved_docs"] == []

    # 2. Valid page retrieval
    ok_state = create_initial_state(
        query="Nội dung trang 2 về BLEU score",
        pdf_path=str(pdf_file),
    )
    with patch("modes.gpu_finetune.retrieval.load_or_parse_selected_pdf", return_value=list(SAMPLE_PDF_CHUNKS)), patch(
        "modes.gpu_finetune.retrieval.llm_client.call_kaggle_specialist", side_effect=RuntimeError("remote down")
    ):
        ok_res = agent.run(ok_state)

    assert len(ok_res["retrieved_docs"]) >= 1
    assert any(int(d.get("page_no") or 0) == 2 for d in ok_res["retrieved_docs"])
    assert ok_res["seen_chunks"]
