"""TASK 005 Phase 5B.2 — Lexical RRF & Seen Chunks Characterization Tests."""

from __future__ import annotations

from agents.agent1_retrieval.core.lexical_rrf import (
    apply_entity_priority_boost,
    execute_lexical_rrf_search,
)
from agents.agent1_retrieval.core.seen_chunks import apply_seen_chunks_dedup
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion


def _sample_corpus() -> list[dict]:
    return [
        {"id": "c1", "doc_id": "d1", "page_no": 1, "character_offset": 0, "context_hash": "h1", "title": "Paper 1", "text": "LoRA uses low-rank matrix decomposition for efficient adaptation."},
        {"id": "c2", "doc_id": "d1", "page_no": 2, "character_offset": 80, "context_hash": "h2", "title": "Paper 1", "text": "QLoRA quantizes weights to 4-bit NormalFloat with double quantization."},
        {"id": "c3", "doc_id": "d2", "page_no": 1, "character_offset": 0, "context_hash": "h3", "title": "Paper 2", "text": "FlashAttention optimizes IO-aware exact attention on GPU SRAM."},
    ]


def test_5b2_lexical_rrf_parity_weighted_unweighted_ties_and_fallback():
    corpus = _sample_corpus()
    fts = SQLiteFTS5Searcher()
    fts.fit(corpus)
    bm25 = SimpleBM25()
    bm25.fit(corpus)
    queries = ["low-rank matrix decomposition", "4-bit NormalFloat"]

    # 1. Exact parity with manual FTS5 + BM25 + reciprocal_rank_fusion (unweighted, top_n=4)
    manual_lists = []
    for q in queries:
        r_f = fts.search(q, top_k=3)
        if r_f:
            manual_lists.append(r_f)
        r_b = bm25.search(q, top_k=3)
        if r_b:
            manual_lists.append(r_b)
    expected_unweighted = reciprocal_rank_fusion(manual_lists, k=60, top_n=4)

    actual_unweighted = execute_lexical_rrf_search(fts, bm25, queries, top_k=3, rrf_top_n=4)
    assert [d["id"] for d in actual_unweighted] == [d["id"] for d in expected_unweighted]
    assert [d["rrf_score"] for d in actual_unweighted] == [d["rrf_score"] for d in expected_unweighted]

    # 2. Weighted RRF (hybrid style: weight = max(0.1, 1.0 - alpha))
    alpha = 0.30
    w = max(0.1, 1.0 - alpha)
    expected_weighted = reciprocal_rank_fusion(manual_lists, k=60, weights=[w] * len(manual_lists), top_n=5)
    actual_weighted = execute_lexical_rrf_search(fts, bm25, queries, top_k=3, rrf_top_n=5, list_weight=w)
    assert [d["id"] for d in actual_weighted] == [d["id"] for d in expected_weighted]
    assert [d["rrf_score"] for d in actual_weighted] == [d["rrf_score"] for d in expected_weighted]

    # 3. Empty fused results -> mode-specific fallback pool
    empty_res = execute_lexical_rrf_search(
        fts, bm25, ["nonexistent_xyz_token_999"], top_k=2, empty_fallback_pool=corpus, empty_fallback_limit=2
    )
    assert [d["id"] for d in empty_res] == ["c1", "c2"]

    # 4. Entity boost (0.35 vs 0.40 vs off) and stable tie-breaking
    # c3 (rank 2, 1/3=0.333) + 0.35*1 = 0.683 > c2 (rank 1, 0.50), < c1 (rank 0, 1.0)
    boosted_1 = apply_entity_priority_boost(corpus, ["FlashAttention"], weight=0.35, limit=3)
    assert [d["id"] for d in boosted_1] == ["c1", "c3", "c2"]
    # c3 with 2 hits (0.333 + 0.35*2 = 1.033 > 1.0) -> promotes to #1
    boosted_2 = apply_entity_priority_boost(corpus, ["FlashAttention", "SRAM"], weight=0.35, limit=3)
    assert boosted_2[0]["id"] == "c3"
    # When no entity matches, original rank order (1/(rank+1)) is preserved (stable tie-break)
    no_match = apply_entity_priority_boost(corpus, ["NoSuchEntity"], weight=0.40, limit=3)
    assert [d["id"] for d in no_match] == ["c1", "c2", "c3"]


def test_5b2_seen_chunks_dedup_metadata_and_legacy_isolation():
    corpus = _sample_corpus()

    # 1. None / empty / legacy strings: legacy ID "c1" deduped, NEVER emitted in retrieved_docs
    res_legacy = apply_seen_chunks_dedup(
        ["c1", None, ""],
        corpus,
        top_k=3,
        retry_count=1,
        merge_seen_into_output=True,  # even with hybrid merge-back, _legacy_id_only must NOT leak!
    )
    assert [d["id"] for d in res_legacy["retrieved_docs"]] == ["c2", "c3"]
    assert all(not d.get("_legacy_id_only") for d in res_legacy["retrieved_docs"])
    assert res_legacy["no_new_evidence"] is False

    # 2. Metadata preservation & distinct doc_id/page_no not collapsed by content alone
    c_doc1 = {"id": "u_a", "doc_id": "d1", "page_no": 1, "character_offset": 10, "context_hash": "ha", "title": "A", "text": "Same text"}
    c_doc2 = {"id": "u_b", "doc_id": "d2", "page_no": 3, "character_offset": 20, "context_hash": "hb", "title": "B", "text": "Same text"}
    res_meta = apply_seen_chunks_dedup([c_doc1], [c_doc1, c_doc2], top_k=5, retry_count=1)
    assert len(res_meta["fresh_docs"]) == 1
    assert res_meta["fresh_docs"][0]["id"] == "u_b"
    assert res_meta["fresh_docs"][0]["doc_id"] == "d2"
    assert res_meta["fresh_docs"][0]["page_no"] == 3
    assert res_meta["fresh_docs"][0]["character_offset"] == 20

    # 3. Dedup by context_hash when id is absent & idempotent repeated merges
    no_id_1 = {"doc_id": "d1", "page_no": 1, "context_hash": "same_hash", "text": "Chunk A"}
    res_hash_1 = apply_seen_chunks_dedup([no_id_1], [no_id_1], top_k=5, retry_count=1)
    assert res_hash_1["fresh_docs"] == []
    assert res_hash_1["no_new_evidence"] is True
    res_hash_2 = apply_seen_chunks_dedup(res_hash_1["seen_chunks"], [no_id_1], top_k=5, retry_count=2)
    assert len(res_hash_2["seen_chunks"]) == len(res_hash_1["seen_chunks"])
