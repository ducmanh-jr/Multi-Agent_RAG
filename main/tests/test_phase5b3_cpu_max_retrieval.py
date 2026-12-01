"""TASK 005 Phase 5B.3.2 — CPUMaxRetrievalAgent Consolidation & Parity Tests."""

from __future__ import annotations

import json
from unittest.mock import patch
import fitz

from modes.cpu_max.retrieval import CPUMaxRetrievalAgent


def _make_pdf(path, pages: list[str]) -> str:
    doc = fitz.open()
    for txt in pages:
        page = doc.new_page()
        page.insert_text((72, 72), txt)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_5b3_cpu_max_corpus_pdfs_rrf_entity_boost_and_storm(tmp_path):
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

    agent = CPUMaxRetrievalAgent()
    agent.settings.CORPUS_PATH = str(corpus_file)
    agent._load_corpus()

    # 1. Global corpus when no PDF selected (Ollama offline)
    with patch("utils.llm_client.probe_ollama_models", return_value={"online": False}):
        out_global = agent.run({"query": "transformers knowledge", "top_k": 3})
    assert any(d["id"] == "g1" for d in out_global["retrieved_docs"])
    assert out_global["perspectives"] == []

    # 2. Missing PDF -> never falls back to global corpus
    with patch("utils.llm_client.probe_ollama_models", return_value={"online": False}):
        out_missing = agent.run({"query": "transformers", "pdf_path": str(tmp_path / "missing.pdf"), "top_k": 3})
    assert out_missing["retrieved_docs"] == []

    # 3. STORM online + max_queries=5 + entity boost 0.35 + multi-PDF
    with (
        patch("utils.llm_client.probe_ollama_models", return_value={"online": True}),
        patch(
            "modes.cpu_max.retrieval.generate_research_perspectives",
            return_value=(["Perf Perspective", "Hw Perspective"], ["s1", "s2", "s3", "s4", "s5"]),
        ),
    ):
        out_storm = agent.run({
            "query": "accuracy on dataset B",
            "pdf_paths": [p1, p2],
            "sub_queries": ["accuracy on dataset"],
            "required_entities": ["LoRA", "94%", "32"],
            "top_k": 2,
        })
    assert len(out_storm["sub_queries"]) <= 5
    assert out_storm["perspectives"] == ["Perf Perspective", "Hw Perspective"]
    assert "94%" in out_storm["retrieved_docs"][0]["text"]
    assert "rrf_score" in out_storm["retrieved_docs"][0]


def test_5b3_cpu_max_summary_sampling_skips_entity_boost_and_seen_chunks(tmp_path):
    pages = [f"Page {i} discusses experiment {i} and LoRA." for i in range(1, 25)]
    big_pdf = _make_pdf(tmp_path / "big.pdf", pages)

    agent = CPUMaxRetrievalAgent()
    # Summary query: skips entity boost and uses distributed sampling (pages >= 16)
    out_sum = agent.run({
        "query": "tóm tắt tài liệu này",
        "pdf_path": big_pdf,
        "required_entities": ["LoRA"],
        "top_k": 8,
    })
    assert len(out_sum["retrieved_docs"]) >= 5
    assert all(int(d.get("page_no", 1)) >= 16 for d in out_sum["retrieved_docs"])

    # seen_chunks dedup & request isolation
    p_iso = _make_pdf(tmp_path / "iso.pdf", ["Alpha model achieves 91% accuracy."])
    with patch("utils.llm_client.probe_ollama_models", return_value={"online": False}):
        r1 = agent.run({"query": "Alpha model", "pdf_path": p_iso, "top_k": 2, "retry_count": 0})
        r2 = agent.run({
            "query": "Alpha model",
            "pdf_path": p_iso,
            "top_k": 2,
            "retry_count": 1,
            "seen_chunks": r1["seen_chunks"],
        })
    assert r2["no_new_evidence"] is True
    assert all(isinstance(c, dict) for c in r2["seen_chunks"])
