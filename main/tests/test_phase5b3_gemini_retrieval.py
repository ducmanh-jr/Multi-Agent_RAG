"""TASK 005 Phase 5B.3.3 — GeminiRetrievalAgent Consolidation & Parity Tests."""

from __future__ import annotations

import json
import fitz

from modes.gemini.retrieval import GeminiRetrievalAgent


def _make_pdf(path, pages: list[str]) -> str:
    doc = fitz.open()
    for txt in pages:
        page = doc.new_page()
        page.insert_text((72, 72), txt)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_5b3_gemini_corpus_pdfs_rrf_entity_boost_and_fallback(tmp_path):
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps({"id": "g1", "doc_id": "global", "page_no": 1, "text": "Global corpus knowledge about transformers."}),
        encoding="utf-8",
    )
    p1 = _make_pdf(tmp_path / "p1.pdf", [
        "Baseline model achieves 80% accuracy on dataset A.",
        "LoRA rank 16 with alpha 32 reaches 94% accuracy on dataset B.",
    ])
    p2 = _make_pdf(tmp_path / "p2.pdf", [
        "FlashAttention accelerates GPU memory bandwidth on T4.",
    ])

    agent = GeminiRetrievalAgent()
    agent.settings.CORPUS_PATH = str(corpus_file)
    agent._load_corpus()

    # 1. Global corpus when no PDF selected
    out_global = agent.run({"query": "transformers knowledge", "top_k": 3})
    assert any(d["id"] == "g1" for d in out_global["retrieved_docs"])

    # 2. Missing PDF -> never falls back to global corpus
    out_missing = agent.run({"query": "transformers", "pdf_path": str(tmp_path / "missing.pdf"), "top_k": 3})
    assert out_missing["retrieved_docs"] == []

    # 3. Multi-PDF + max_queries=4 + rrf_k=60 + rrf_top_n=top_k+2 + entity boost 0.35
    out_multi = agent.run({
        "query": "accuracy on dataset B",
        "pdf_paths": [p1, p2],
        "sub_queries": ["accuracy on dataset", "q2", "q3", "q4", "q5_ignored"],
        "required_entities": ["LoRA", "94%", "32"],
        "top_k": 2,
    })
    assert len(out_multi["retrieved_docs"]) == 2
    assert "94%" in out_multi["retrieved_docs"][0]["text"]
    assert "rrf_score" in out_multi["retrieved_docs"][0]

    # 4. Empty fused -> active_pool[:top_k] fallback
    out_empty = agent.run({
        "query": "nonexistent_xyz_token_999",
        "pdf_path": p1,
        "sub_queries": ["nonexistent_xyz_token_999"],
        "top_k": 1,
    })
    assert len(out_empty["retrieved_docs"]) == 1

    # 5. seen_chunks dedup, retry & request isolation
    r1 = agent.run({"query": "FlashAttention", "pdf_path": p2, "top_k": 2, "retry_count": 0})
    r2 = agent.run({
        "query": "FlashAttention",
        "pdf_path": p2,
        "top_k": 2,
        "retry_count": 1,
        "seen_chunks": r1["seen_chunks"],
    })
    assert r2["no_new_evidence"] is True
    assert all(isinstance(c, dict) for c in r2["seen_chunks"])
