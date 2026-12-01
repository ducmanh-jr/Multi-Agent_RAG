"""TASK 005 Phase 5B Step 5B.1 — Corpus Loader & Searcher Builder Tests."""

from __future__ import annotations

import json
import os
import time
import fitz

from agents.agent1_retrieval.core.corpus import load_corpus_into_searchers
from agents.agent1_retrieval.core.searchers import build_active_searchers, resolve_pdf_paths
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from modes.gpu_finetune.retrieval import GPUFinetuneRetrievalAgent


def _make_pdf(path, text: str) -> str:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_5b1_load_corpus_into_searchers(tmp_path):
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        "\n".join([
            json.dumps({"id": "c1", "doc_id": "d1", "text": "Attention mechanism scales with sequence length."}),
            json.dumps({"id": "c2", "doc_id": "d2", "text": "QLoRA uses 4-bit NormalFloat quantization."}),
        ]),
        encoding="utf-8",
    )
    fts = SQLiteFTS5Searcher()
    bm25 = SimpleBM25()
    count = load_corpus_into_searchers(str(corpus_file), fts, bm25)
    assert count == 2
    assert len(fts.search("NormalFloat", top_k=2)) >= 1
    assert len(bm25.search("NormalFloat", top_k=2)) >= 1
    assert load_corpus_into_searchers(str(tmp_path / "missing.jsonl"), fts, bm25) == 0


def test_5b1_pdf_selection_single_multi_duplicate_missing_partial_corrupt(tmp_path):
    p1 = _make_pdf(tmp_path / "p1.pdf", "Alpha model achieves 91% accuracy on benchmark A.")
    p2 = _make_pdf(tmp_path / "p2.pdf", "Beta model reduces memory usage by 50% on benchmark B.")
    missing = str(tmp_path / "does_not_exist.pdf")
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\nCORRUPT_BINARY_DATA_XYZ")

    default_fts = SQLiteFTS5Searcher()
    default_fts.fit([{"id": "global_1", "doc_id": "global", "text": "Global corpus fallback chunk."}])
    default_bm25 = SimpleBM25()
    default_bm25.fit([{"id": "global_1", "doc_id": "global", "text": "Global corpus fallback chunk."}])

    # 1. No selection -> uses default global searchers
    res_none = build_active_searchers(default_fts5=default_fts, default_bm25=default_bm25)
    assert res_none["pdf_status"] == "NO_SELECTION"
    assert res_none["fts5"] is default_fts

    # 2. Single PDF
    res_single = build_active_searchers(pdf_path=p1, default_fts5=default_fts, default_bm25=default_bm25)
    assert res_single["pdf_status"] == "SUCCESS"
    assert len(res_single["fts5"].search("Alpha", top_k=3)) >= 1

    # 3. Multiple PDFs + duplicate path -> deduplicated, both searchable
    res_multi = build_active_searchers(
        pdf_path=p1,
        pdf_paths=[p1, p2, os.path.abspath(p2)],
        default_fts5=default_fts,
        default_bm25=default_bm25,
    )
    assert res_multi["pdf_status"] == "SUCCESS"
    assert len(res_multi["valid_paths"]) == 2
    assert len(res_multi["fts5"].search("Alpha", top_k=5)) >= 1
    assert len(res_multi["fts5"].search("Beta", top_k=5)) >= 1

    # 4. Missing PDF -> MISSING, NEVER falls back to global corpus!
    res_missing = build_active_searchers(pdf_path=missing, default_fts5=default_fts, default_bm25=default_bm25)
    assert res_missing["pdf_status"] == "MISSING"
    assert res_missing["fts5"] is None
    assert res_missing["bm25"] is None
    assert missing in res_missing["missing_paths"]

    # 5. Mixed valid + missing -> PARTIAL
    res_partial = build_active_searchers(pdf_paths=[p1, missing], default_fts5=default_fts, default_bm25=default_bm25)
    assert res_partial["pdf_status"] == "PARTIAL"
    assert res_partial["fts5"] is not None
    assert missing in res_partial["missing_paths"]

    # 6. Corrupt PDF -> TOTAL_FAILURE, NEVER falls back to global corpus!
    res_corrupt = build_active_searchers(pdf_path=str(corrupt), default_fts5=default_fts, default_bm25=default_bm25)
    assert res_corrupt["pdf_status"] == "TOTAL_FAILURE"
    assert res_corrupt["fts5"] is None


def test_5b1_cache_hit_miss_eviction_and_content_invalidation(tmp_path):
    cache: dict = {}
    pdfs = [_make_pdf(tmp_path / f"doc_{i}.pdf", f"Document {i} contains unique keyword kw_{i}.") for i in range(9)]

    # Miss then hit on doc_0
    r0_miss = build_active_searchers(pdf_path=pdfs[0], index_cache=cache, max_cache_size=8)
    assert r0_miss["cache_hit"] is False
    r0_hit = build_active_searchers(pdf_path=pdfs[0], index_cache=cache, max_cache_size=8)
    assert r0_hit["cache_hit"] is True
    assert r0_hit["fts5"] is r0_miss["fts5"]

    # Request isolation: doc_1 does not leak doc_0
    r1 = build_active_searchers(pdf_path=pdfs[1], index_cache=cache, max_cache_size=8)
    assert r1["cache_hit"] is False
    assert r1["fts5"].search("kw_0", top_k=3) == []
    assert len(r1["fts5"].search("kw_1", top_k=3)) >= 1

    # FIFO eviction at max_cache_size=8 when adding doc_2..doc_8 (9 total)
    for p in pdfs[2:]:
        build_active_searchers(pdf_path=p, index_cache=cache, max_cache_size=8)
    assert len(cache) == 8
    # doc_0 (oldest) was evicted -> re-querying doc_0 is a cache miss
    r0_evicted = build_active_searchers(pdf_path=pdfs[0], index_cache=cache, max_cache_size=8)
    assert r0_evicted["cache_hit"] is False

    # Content/mtime invalidation: overwrite doc_8 with new content & preserved mtime
    import core.tools as core_tools
    if hasattr(core_tools, "_PDF_CHUNK_CACHE"):
        core_tools._PDF_CHUNK_CACHE.clear()
    if hasattr(core_tools, "_PDF_CACHE"):
        core_tools._PDF_CACHE.clear()
    target = pdfs[8]
    orig_stat = os.stat(target)
    _make_pdf(target, "Document 8 replaced content with new_token_xyz.")
    os.utime(target, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))  # force same mtime!
    r8_updated = build_active_searchers(pdf_path=target, index_cache=cache, max_cache_size=8)
    assert r8_updated["cache_hit"] is False
    assert len(r8_updated["fts5"].search("new_token_xyz", top_k=3)) >= 1


def test_5b1_gpu_finetune_supports_pdf_paths(tmp_path):
    p1 = _make_pdf(tmp_path / "g1.pdf", "First paper introduces Sparse Attention.")
    p2 = _make_pdf(tmp_path / "g2.pdf", "Second paper evaluates FlashDecoding speedups.")
    agent = GPUFinetuneRetrievalAgent()
    agent._corpus_loaded = True
    out = agent.run({"query": "FlashDecoding speedups", "pdf_paths": [p1, p2], "top_k": 4})
    assert any("FlashDecoding" in d.get("text", "") for d in out["retrieved_docs"])
