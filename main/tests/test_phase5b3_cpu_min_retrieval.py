"""TASK 005 Phase 5B.3.1 — CPUMinRetrievalAgent Consolidation & Parity Tests."""

from __future__ import annotations

import json
import fitz

from modes.cpu_min.retrieval import CPUMinRetrievalAgent


def _make_pdf(path, pages: list[str]) -> str:
    doc = fitz.open()
    for txt in pages:
        page = doc.new_page()
        page.insert_text((72, 72), txt)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_5b3_cpu_min_single_multi_global_rrf_and_coverage_retry(tmp_path):
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps({"id": "g1", "doc_id": "global", "page_no": 1, "text": "Global corpus knowledge about transformers."}),
        encoding="utf-8",
    )

    p1 = _make_pdf(tmp_path / "p1.pdf", ["LoRA uses low-rank adaptation with rank 8 achieving 92% accuracy."])
    p2 = _make_pdf(tmp_path / "p2.pdf", ["QLoRA uses 4-bit NormalFloat quantization on T4 GPUs."])

    agent = CPUMinRetrievalAgent()
    agent.settings.CORPUS_PATH = str(corpus_file)
    agent._load_corpus()

    # 1. Global corpus when no PDF selected
    out_global = agent.run({"query": "transformers knowledge", "top_k": 3})
    assert any(d["id"] == "g1" for d in out_global["retrieved_docs"])

    # 2. Single PDF + unweighted RRF + exact rrf_score
    out_single = agent.run({
        "query": "LoRA rank 8",
        "pdf_path": p1,
        "sub_queries": ["LoRA rank 8", "low-rank adaptation"],
        "required_entities": ["LoRA", "92%"],
        "top_k": 3,
    })
    assert len(out_single["retrieved_docs"]) >= 1
    assert "rrf_score" in out_single["retrieved_docs"][0]
    assert "92%" in out_single["retrieved_docs"][0]["text"]

    # 3. Multiple PDFs
    out_multi = agent.run({
        "query": "NormalFloat quantization",
        "pdf_paths": [p1, p2],
        "top_k": 4,
    })
    assert any("NormalFloat" in d["text"] for d in out_multi["retrieved_docs"])

    # 4. Missing PDF -> never falls back to global corpus
    out_missing = agent.run({"query": "transformers", "pdf_path": str(tmp_path / "missing.pdf"), "top_k": 3})
    assert out_missing["retrieved_docs"] == []

    # 5. Coverage retry (required_entities missing from initial sub_query -> triggers bilingual + entity expansion top_k + 2)
    out_cov = agent.run({
        "query": "hiệu suất",
        "pdf_path": p1,
        "sub_queries": ["nonexistent_token_xyz"],
        "required_entities": ["LoRA", "92%"],
        "top_k": 2,
    })
    assert any("LoRA" in d["text"] for d in out_cov["retrieved_docs"])


def test_5b3_cpu_min_distributed_sampling_cache_and_seen_chunks(tmp_path):
    # Multi-page PDF (>20 pages) to test frontmatter skip (pages 1-15) & distributed sampling
    pages = [f"Page {i} content with details about experiment {i}." for i in range(1, 25)]
    big_pdf = _make_pdf(tmp_path / "big.pdf", pages)

    agent = CPUMinRetrievalAgent()
    out_sum = agent.run({"query": "tóm tắt toàn bộ tài liệu", "pdf_path": big_pdf, "top_k": 8})
    assert len(out_sum["retrieved_docs"]) >= 5
    # Frontmatter (pages 1..15) skipped when max_page > 20
    assert all(int(d.get("page_no", 1)) >= 16 for d in out_sum["retrieved_docs"])

    # Cache hit & FIFO eviction (max 8) + request isolation
    pdfs = [_make_pdf(tmp_path / f"c_{i}.pdf", [f"Unique doc_{i} token_{i}"]) for i in range(9)]
    for p in pdfs:
        agent.run({"query": "Unique", "pdf_path": p, "top_k": 2})
    assert len(agent._doc_index_cache) == 8

    # seen_chunks dedup on retry
    p_dedup = _make_pdf(tmp_path / "dedup.pdf", ["Alpha model achieves 91% accuracy."])
    r1 = agent.run({"query": "Alpha model", "pdf_path": p_dedup, "top_k": 2, "retry_count": 0})
    r2 = agent.run({
        "query": "Alpha model",
        "pdf_path": p_dedup,
        "top_k": 2,
        "retry_count": 1,
        "seen_chunks": r1["seen_chunks"],
    })
    assert r2["no_new_evidence"] is True
    assert all(isinstance(c, dict) for c in r2["seen_chunks"])
