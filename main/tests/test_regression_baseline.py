"""TASK 001 + TASK 002 — Regression & Baseline Characterization Tests.

- Groups A-E (formerly B1-B3): Regression tests verifying TASK 002 Evidence Integrity,
  Fail-Closed Verdict Validation, Status Contract, Direct Assistant, and MIXED_QA Routing.
- B4-B7: Remaining TASK 001 characterization tests (deferred to TASK 003/004).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest

from core.state import AgentState
from core.graph import route_after_fact_check, retry_loop_node, direct_assistant_node
from core.verifier import (
    finalize_fact_check_contract,
    verify_evidence_span_provenance,
    ensure_inline_citations,
)
from agents.agent4_fact_checker.node import FactCheckerAgent
from agents.agent3_summarizer.components.critic import evaluate_critic_contract
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion
from agents.agent2_reader.tools.pdf_parser import parse_pdf_document


# ---------------------------------------------------------------------------
# TASK 003 Group A1 — Critic Fail-Closed & No NameError
# ---------------------------------------------------------------------------

def test_t3_a1_critic_handles_valid_malformed_invalid_empty_and_error_payloads():
    """Critic must fail-closed on malformed/invalid/empty/error payloads without NameError."""
    claims = [{"id": "c1", "text": "Accuracy is 95%."}]
    spans = [{"id": "s1", "source_id": "u1", "quote": "Accuracy is 95%."}]

    # 1. Valid JSON
    with patch(
        "agents.agent3_summarizer.components.critic.llm_client.generate_json",
        return_value={"approved_claim_ids": ["c1"], "critic_warnings": [], "action": "approve"},
    ):
        ok_res = evaluate_critic_contract("Accuracy is 95%.", claims, spans)
        assert ok_res["critic_action"] == "approve"
        assert ok_res["processing_status"] == "SUCCESS"
        assert len(ok_res["claims"]) == 1

    # 2. Error / Empty / Malformed / Invalid schema -> all fail-closed
    for bad_payload in ({"error": "timeout"}, {}, None, "not-a-dict", {"invalid": True}):
        with patch("agents.agent3_summarizer.components.critic.llm_client.generate_json", return_value=bad_payload):
            bad_res = evaluate_critic_contract("Accuracy is 95%.", claims, spans)
            assert bad_res["critic_action"] == "verification_failed"
            assert bad_res["processing_status"] == "VERIFICATION_FAILED"
            assert bad_res["claims"] == []


# ---------------------------------------------------------------------------
# TASK 002 Group A — Claim-Level Provenance (Real FactCheckerAgent & Verifier)
# ---------------------------------------------------------------------------

def test_a1_empty_evidence_spans_fails_provenance_and_never_marks_support():
    """Empty evidence_spans must fail provenance_ok and downgrade SUPPORT to not_enough_info."""
    fc = FactCheckerAgent()
    fc.judge = MagicMock()
    fc.judge.judge_claim.return_value = {
        "status": "support",
        "confidence": 0.9,
        "reason": "Matched text",
    }
    state: AgentState = {
        "query": "What is X?",
        "answer": "X is 42.",
        "claims": [{"claim_id": "c1", "text": "X is 42."}],
        "evidence_spans": [],
        "source_units": [{"id": "u1", "doc_id": "d1", "page_no": 1, "text": "X is 42."}],
        "retrieved_docs": [],
        "seen_chunks": [],
        "retry_count": 0,
    }
    out = fc.run(state)
    assert len(out["verified_claims"]) == 0
    assert len(out["rejected_claims"]) == 1
    assert out["rejected_claims"][0]["provenance_ok"] is False
    assert out["evidence_status"] == "NOT_FOUND"
    assert out["fact_check_label"] == "not_enough_info"
    assert "Matched text" in out["rejected_claims"][0]["reasoning"]


def test_a2_claim_b_without_evidence_cannot_inherit_claim_a_provenance():
    """Critical Test 1: Claim A has valid evidence; Claim B has none -> Claim B MUST be rejected."""
    spans = [{"id": "s1", "source_unit_id": "u1", "doc_id": "d1", "page_no": 1, "quote": "Model A got 90%."}]
    units = [{"id": "u1", "doc_id": "d1", "page_no": 1, "text": "Model A got 90%."}]

    ok, _ = verify_evidence_span_provenance(spans[0], units)
    assert ok is True

    # Test via finalize_fact_check_contract (100% real)
    out = finalize_fact_check_contract(
        verified_claims=[
            {"claim_id": "c1", "text": "Model A got 90%.", "evidence_ids": ["s1"], "status": "SUPPORT", "confidence": 0.9},
            {"claim_id": "c2", "text": "Fabricated claim with no span.", "status": "SUPPORT", "confidence": 0.9},
        ],
        rejected_claims=[],
        evidence_gaps=[],
        evidence_spans=spans,
        source_units=units,
        query="Test?",
    )
    assert len(out["verified_claims"]) == 1
    assert out["verified_claims"][0]["claim_id"] == "c1"
    assert len(out["rejected_claims"]) == 1
    assert out["rejected_claims"][0]["claim_id"] == "c2"
    assert out["rejected_claims"][0]["provenance_ok"] is False
    assert out["evidence_status"] == "PARTIAL"
    assert out["fact_check_label"] == "not_enough_info"

    # Also test via FactCheckerAgent.run
    fc = FactCheckerAgent()
    fc.judge = MagicMock()
    fc.judge.judge_claim.return_value = {"status": "support", "confidence": 0.9, "reason": "ok"}
    fc_out = fc.run({
        "query": "Test?",
        "answer": "Model A got 90%. Fabricated claim with no span.",
        "claims": [
            {"id": "c1", "text": "Model A got 90%.", "evidence_ids": ["s1"]},
            {"id": "c2", "text": "Fabricated claim with no span."},
        ],
        "evidence_spans": spans,
        "source_units": units,
    })
    assert len(fc_out["verified_claims"]) == 1
    assert len(fc_out["rejected_claims"]) == 1
    assert fc_out["rejected_claims"][0]["provenance_ok"] is False
    assert fc_out["evidence_status"] == "PARTIAL"


def test_a3_invalid_span_or_missing_source_rejects_support():
    """Source exists but span quote/doc_id is invalid, or no source -> provenance fails."""
    bad_spans = [{"id": "s1", "source_unit_id": "u1", "doc_id": "wrong_doc", "page_no": 1, "quote": "Model A got 90%."}]
    units = [{"id": "u1", "doc_id": "d1", "page_no": 1, "text": "Model A got 90%."}]
    out = finalize_fact_check_contract(
        verified_claims=[{"claim_id": "c1", "text": "Model A got 90%.", "evidence_ids": ["s1"], "status": "SUPPORT"}],
        rejected_claims=[],
        evidence_gaps=[],
        evidence_spans=bad_spans,
        source_units=units,
        query="Test?",
    )
    assert len(out["verified_claims"]) == 0
    assert out["evidence_status"] == "NOT_FOUND"

    out_no_src = finalize_fact_check_contract(
        verified_claims=[{"claim_id": "c1", "text": "Model A got 90%.", "evidence_ids": ["s1"], "status": "SUPPORT"}],
        rejected_claims=[],
        evidence_gaps=[],
        evidence_spans=bad_spans,
        source_units=[],
        query="Test?",
    )
    assert len(out_no_src["verified_claims"]) == 0
    assert out_no_src["evidence_status"] == "NOT_FOUND"


# ---------------------------------------------------------------------------
# TASK 002 Group B — Fail-Closed Verdict Validation (gpu_max & gemini)
# ---------------------------------------------------------------------------

def test_b_verdict_validation_fail_closed_cases():
    """Critical Test 2: Missing/nonexistent/duplicate claim_id, missing/invalid status -> fail-closed."""
    from modes.gpu_max.fact_checker import GPUMaxFactCheckerAgent
    from modes.gemini.fact_checker import GeminiFactCheckerAgent

    c1_txt = "Model Alpha achieved strong results on the standard benchmark."
    c2_txt = "Model Beta reduced latency by half in production tests."
    units = [{"id": "u1", "doc_id": "d1", "page_no": 1, "text": f"{c1_txt} {c2_txt}"}]
    spans = [
        {"id": "s1", "source_unit_id": "u1", "doc_id": "d1", "page_no": 1, "quote": c1_txt},
        {"id": "s2", "source_unit_id": "u1", "doc_id": "d1", "page_no": 1, "quote": c2_txt},
    ]
    base_state: AgentState = {
        "query": "Test?",
        "answer": f"{c1_txt} {c2_txt}",
        "claims": [
            {"id": "claim_1", "text": c1_txt, "evidence_ids": ["s1"]},
            {"id": "claim_2", "text": c2_txt, "evidence_ids": ["s2"]},
        ],
        "source_units": units,
        "evidence_spans": spans,
    }

    gpu_fc = GPUMaxFactCheckerAgent()
    gpu_fc.settings.REMOTE_INFERENCE_URL = "http://mock-remote"

    # Case 1: Missing claim_id + nonexistent claim_id + missing status + invalid status
    malformed_results = [
        {"status": "SUPPORT", "rationale": "no claim_id"},
        {"claim_id": "nonexistent", "status": "SUPPORT"},
        {"claim_id": "claim_1", "rationale": "missing status"},
        {"claim_id": "claim_2", "status": "MAYBE_TRUE"},
    ]
    with patch("utils.llm_client.llm_client.call_gpu_max_32b", return_value={"parsed": {"results": malformed_results}}):
        out_gpu = gpu_fc.run(dict(base_state))
    with patch("modes.gemini.fact_checker.llm_client._call_gemini", return_value=__import__("json").dumps({"results": malformed_results})):
        out_gem = GeminiFactCheckerAgent().run(dict(base_state))

    for out in (out_gpu, out_gem):
        assert len(out["verified_claims"]) == 0
        assert len(out["rejected_claims"]) == 2
        assert out["evidence_status"] == "NOT_FOUND"
        assert out["fact_check_label"] == "not_enough_info"

    # Case 2: Duplicate claim_id -> fail-closed; valid claim_id -> SUPPORT
    partial_dup = [
        {"claim_id": "claim_1", "status": "SUPPORT"},
        {"claim_id": "claim_1", "status": "CONTRADICT"},
        {"claim_id": "claim_2", "status": "SUPPORT"},
    ]
    with patch("utils.llm_client.llm_client.call_gpu_max_32b", return_value={"parsed": {"results": partial_dup}}):
        out_dup = gpu_fc.run(dict(base_state))
    assert len(out_dup["verified_claims"]) == 1
    assert out_dup["verified_claims"][0]["claim_id"] == "claim_2"
    assert len(out_dup["rejected_claims"]) == 1
    assert out_dup["evidence_status"] == "PARTIAL"


# ---------------------------------------------------------------------------
# TASK 002 Group C — Processing Status & Evidence Status Contract
# ---------------------------------------------------------------------------

def test_c_processing_and_evidence_status_semantics():
    """Critical Test 3: processing_status (pipeline execution) vs evidence_status (evidence outcome)."""
    units = [{"id": "u1", "doc_id": "d1", "page_no": 1, "text": "Accuracy is 90%."}]
    spans = [{"id": "s1", "source_unit_id": "u1", "doc_id": "d1", "page_no": 1, "quote": "Accuracy is 90%."}]

    # 1. SUCCESS + FOUND
    out_found = finalize_fact_check_contract(
        verified_claims=[{"claim_id": "c1", "text": "Accuracy is 90%.", "evidence_ids": ["s1"], "status": "SUPPORT"}],
        rejected_claims=[],
        evidence_gaps=[],
        evidence_spans=spans,
        source_units=units,
        query="Acc?",
    )
    assert out_found["processing_status"] == "SUCCESS"
    assert out_found["evidence_status"] == "FOUND"
    assert out_found["fact_check_label"] == "support"

    # 2. SUCCESS + PARTIAL
    out_partial = finalize_fact_check_contract(
        verified_claims=[{"claim_id": "c1", "text": "Accuracy is 90%.", "evidence_ids": ["s1"], "status": "SUPPORT"}],
        rejected_claims=[{"claim_id": "c2", "text": "Recall is 80%.", "status": "NOT_ENOUGH_INFO"}],
        evidence_gaps=[],
        evidence_spans=spans,
        source_units=units,
        query="Acc & Recall?",
    )
    assert out_partial["processing_status"] == "SUCCESS"
    assert out_partial["evidence_status"] == "PARTIAL"
    assert out_partial["fact_check_label"] == "not_enough_info"

    # 3. SUCCESS + NOT_FOUND (pipeline succeeded, evidence absent)
    out_not_found = finalize_fact_check_contract(
        verified_claims=[],
        rejected_claims=[{"claim_id": "c1", "text": "Missing info.", "status": "NOT_ENOUGH_INFO"}],
        evidence_gaps=[],
        evidence_spans=[],
        source_units=[],
        query="Test?",
    )
    assert out_not_found["processing_status"] == "SUCCESS"
    assert out_not_found["evidence_status"] == "NOT_FOUND"
    assert out_not_found["fact_check_label"] == "not_enough_info"

    # 4. VERIFICATION_FAILED + CONFLICTING_EVIDENCE
    out_conflict = finalize_fact_check_contract(
        verified_claims=[],
        rejected_claims=[{"claim_id": "c1", "text": "Contradicted info.", "status": "CONTRADICT"}],
        evidence_gaps=[],
        evidence_spans=[],
        source_units=units,
        query="Test?",
    )
    assert out_conflict["processing_status"] == "VERIFICATION_FAILED"
    assert out_conflict["evidence_status"] == "CONFLICTING_EVIDENCE"
    assert out_conflict["fact_check_label"] == "contradict"


# ---------------------------------------------------------------------------
# TASK 002 Group D — Direct Assistant Confidence Integrity
# ---------------------------------------------------------------------------

def test_d_direct_assistant_does_not_claim_support_or_high_confidence():
    """Critical Test 5: GENERAL_QA succeeds without pretending fact-check SUPPORT or calibrated HIGH confidence."""
    with patch("core.graph.llm_client.generate", return_value="Python is a programming language."):
        out = direct_assistant_node({"query": "What is Python?", "mode": "cpu_min"})
    assert out["processing_status"] == "SUCCESS"
    assert out["evidence_status"] == "NOT_APPLICABLE"
    assert out["fact_check_label"] != "support"
    assert out["confidence"] != "high"


# ---------------------------------------------------------------------------
# TASK 002 Group E — MIXED_QA Verification Routing Integrity
# ---------------------------------------------------------------------------

def test_e_mixed_qa_respects_verification_failures_and_contradictions():
    """Critical Test 4: MIXED_QA must NOT bypass verification on contradict / VERIFICATION_FAILED / NOT_FOUND."""
    # Contradict / VERIFICATION_FAILED with retries remaining -> retry_loop_node
    assert route_after_fact_check({
        "primary_intent": "MIXED_QA",
        "fact_check_label": "contradict",
        "evidence_status": "CONFLICTING_EVIDENCE",
        "processing_status": "VERIFICATION_FAILED",
        "verified_claims": [],
        "rejected_claims": [{"claim_id": "c1"}],
        "retry_count": 0,
    }) == "retry_loop_node"

    # Contradict / VERIFICATION_FAILED with retries exhausted -> escalation_node (never writer_node!)
    assert route_after_fact_check({
        "primary_intent": "MIXED_QA",
        "fact_check_label": "contradict",
        "evidence_status": "CONFLICTING_EVIDENCE",
        "processing_status": "VERIFICATION_FAILED",
        "verified_claims": [],
        "rejected_claims": [{"claim_id": "c1"}],
        "retry_count": 5,
    }) == "escalation_node"

    # NOT_FOUND with retries exhausted -> escalation_node
    assert route_after_fact_check({
        "primary_intent": "MIXED_QA",
        "fact_check_label": "not_enough_info",
        "evidence_status": "NOT_FOUND",
        "processing_status": "SUCCESS",
        "verified_claims": [],
        "retry_count": 5,
    }) == "escalation_node"

    # FOUND or PARTIAL with verified claims -> writer_node
    assert route_after_fact_check({
        "primary_intent": "MIXED_QA",
        "fact_check_label": "support",
        "evidence_status": "FOUND",
        "processing_status": "SUCCESS",
        "verified_claims": [{"claim_id": "c1"}],
        "retry_count": 0,
    }) == "writer_node"

    assert route_after_fact_check({
        "primary_intent": "MIXED_QA",
        "fact_check_label": "not_enough_info",
        "evidence_status": "PARTIAL",
        "processing_status": "SUCCESS",
        "verified_claims": [{"claim_id": "c1"}],
        "retry_count": 0,
    }) == "writer_node"


# ---------------------------------------------------------------------------
# TASK 004 — State Lifecycle, seen_chunks, Retry & Planner Regression Tests
# ---------------------------------------------------------------------------

def test_t4_a_seen_chunks_normalization_dedup_and_cross_mode_safety():
    """TASK 004 Group A: seen_chunks unified as list[dict]; handles str, dict, list, None, invalid;
    GPUFinetuneRetrievalAgent stores full dicts and FactCheckerAgent never crashes or treats ID-only as evidence.
    """
    from core.state import normalize_seen_chunks, merge_seen_chunks
    from modes.gpu_finetune.retrieval import GPUFinetuneRetrievalAgent

    # 1. Normalization handles None, non-list, str, dict, duplicates, invalid items
    assert normalize_seen_chunks(None) == []
    assert normalize_seen_chunks("not-a-list") == []
    normed = normalize_seen_chunks([
        "legacy_id_1",
        "legacy_id_1",
        {"id": "c1", "text": "Chunk 1 text", "doc_id": "d1", "page_no": 1},
        {"id": "c1", "text": "Duplicate c1"},
        {"context_hash": "hash_2", "text": "Chunk 2 by hash"},
        {"context_hash": "hash_2", "text": "Duplicate hash_2"},
        12345,
        "",
    ])
    assert len(normed) == 3
    assert normed[0] == {"id": "legacy_id_1", "_legacy_id_only": True}
    assert normed[1]["id"] == "c1"
    assert normed[2]["context_hash"] == "hash_2"

    # 2. merge_seen_chunks deduplicates stably by id / context_hash
    merged = merge_seen_chunks(normed, [
        {"id": "c1", "text": "Should not duplicate"},
        {"id": "c3", "text": "Chunk 3 new"},
    ])
    assert len(merged) == 4
    assert merged[-1]["id"] == "c3"

    # 3. FactCheckerAgent safely ignores legacy str IDs without AttributeError and never treats them as evidence
    fc = FactCheckerAgent()
    out = fc.run({
        "query": "Test",
        "answer": "Some answer",
        "claims": [],
        "seen_chunks": ["chunk_id_1", None, {"id": "c2", "text": "Real chunk text"}],
        "retrieved_docs": [],
        "source_units": [],
    })
    assert out["evidence_status"] == "NOT_FOUND"

    # 4. GPUFinetuneRetrievalAgent stores full chunk dicts in seen_chunks and uses updated top_k/sub_queries
    agent = GPUFinetuneRetrievalAgent()
    agent._corpus_loaded = True
    sample_chunks = [
        {"id": f"chunk_{i}", "doc_id": "docA", "page_no": 1, "text": f"LoRA rank {i} achieves 9{i}% accuracy."}
        for i in range(1, 6)
    ]
    with patch("modes.gpu_finetune.retrieval.load_or_parse_selected_pdf", return_value=sample_chunks):
        r1 = agent.run({"query": "LoRA rank accuracy", "pdf_path": "dummy.pdf", "top_k": 2, "retry_count": 0})
        assert len(r1["retrieved_docs"]) == 2
        assert all(isinstance(x, dict) and "text" in x for x in r1["seen_chunks"])

        # Second attempt with higher top_k=4 and prior seen_chunks -> retrieves new unseen chunks and keeps dicts
        r2 = agent.run({
            "query": "LoRA rank accuracy",
            "pdf_path": "dummy.pdf",
            "top_k": 4,
            "alpha": 0.3,
            "sub_queries": ["LoRA rank accuracy", "rank 3 4 5"],
            "retry_count": 1,
            "seen_chunks": r1["seen_chunks"],
        })
        assert len(r2["seen_chunks"]) >= len(r1["seen_chunks"])
        assert all(isinstance(x, dict) and "text" in x for x in r2["seen_chunks"])


def test_t4_b_c_state_isolation_retry_planner_and_escalation():
    """TASK 004 Groups B & C:
    - Two consecutive requests via create_initial_state are isolated.
    - retry_loop_node calls planner with evidence_gaps, updates top_k/alpha/sub_queries,
      resets Attempt State, and preserves Request & Cumulative Retry Context.
    - Max retries & unrecoverable errors terminate at escalation_node.
    """
    from core.state import create_initial_state
    from core.graph import route_after_summarizer

    # 1. Two independent requests do not leak State
    req1 = create_initial_state("Question 1")
    req1["verified_claims"] = [{"claim_id": "old"}]  # type: ignore[typeddict-unknown-key]
    req2 = create_initial_state("Question 2")
    assert "verified_claims" not in req2
    assert req2["retry_count"] == 0
    assert req2["reasoning_trace"] == []

    # 2. retry_loop_node resets Attempt State & updates strategy via Planner
    seen = [{"id": "u1", "text": "Old chunk"}]
    prior_state: AgentState = {
        "query": "Explain LoRA rank.",
        "pdf_path": "paper.pdf",
        "retry_count": 0,
        "seen_chunks": seen,
        "evidence_gaps": [{"missing_aspect": "rank ablation", "suggested_query": "LoRA rank ablation table"}],
        "critic_feedback": {"missing_key_points": ["exact rank 8 vs 16"]},
        "processing_status": "VERIFICATION_FAILED",
        "evidence_status": "NOT_FOUND",
        "fact_check_label": "not_enough_info",
        "verified_claims": [{"claim_id": "old"}],
        "rejected_claims": [{"claim_id": "old_rej"}],
        "answer": "Old stale answer",
        "final_report": "Old stale report",
        "no_new_evidence": True,
        "top_k": 5,
        "alpha": 0.5,
    }
    out = retry_loop_node(prior_state)
    assert out["retry_count"] == 1
    assert out["top_k"] > 5
    assert out["alpha"] != 0.5
    assert any("ablation" in q.lower() or "rank" in q.lower() for q in out["sub_queries"])
    # Attempt State reset:
    assert out["answer"] == ""
    assert out["final_report"] == ""
    assert out["verified_claims"] == []
    assert out["rejected_claims"] == []
    assert out["evidence_gaps"] == []
    assert out["processing_status"] == "RUNNING"
    assert out["no_new_evidence"] is False
    # Cumulative context not overwritten:
    assert "seen_chunks" not in out
    assert "query" not in out

    # 3. Max retries & unrecoverable errors terminate at escalation_node
    assert route_after_fact_check({
        "fact_check_label": "not_enough_info",
        "evidence_status": "NOT_FOUND",
        "processing_status": "SUCCESS",
        "retry_count": 3,
        "max_reflection_loops": 3,
    }) == "escalation_node"

    for unrecoverable in ("EXTRACTION_FAILED", "PARSING_FAILED", "LLM_FAILED", "RETRIEVAL_FAILED"):
        assert route_after_fact_check({
            "fact_check_label": "not_enough_info",
            "evidence_status": "NOT_FOUND",
            "processing_status": unrecoverable,
            "retry_count": 0,
        }) == "escalation_node"
        assert route_after_summarizer({
            "processing_status": unrecoverable,
            "critic_action": "request_more_context",
            "retry_count": 0,
        }) == "escalation_node"


def test_t3_b2_and_a3_pdf_parsing_and_cpu_max_reader_contract(tmp_path):
    """TASK 003 B2 & A3: parse_pdf_document distinguishes valid, empty/no-text, corrupted, and non-PDF binary;
    CPUMaxReaderAgent unpacks (schema, units) correctly without AttributeError.
    """
    import fitz
    from modes.cpu_max.reader import CPUMaxReaderAgent

    # 1. Valid PDF
    valid_pdf = tmp_path / "valid.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Multi-Agent RAG achieves 92.5% accuracy on Table 1.")
    doc.save(str(valid_pdf))
    doc.close()

    schema, units = parse_pdf_document(str(valid_pdf))
    assert schema["parse_status"] == "SUCCESS"
    assert len(units) >= 1
    assert "92.5%" in units[0].text

    # CPUMaxReaderAgent fallback on valid PDF
    reader = CPUMaxReaderAgent()
    r_out = reader.run({"retrieved_docs": [], "pdf_paths": [str(valid_pdf)]})
    assert len(r_out["source_units"]) >= 1
    assert "92.5%" in r_out["source_units"][0]["text"]

    # 2. Valid PDF with no extractable text (empty page) -> NO_TEXT, []
    empty_pdf = tmp_path / "empty.pdf"
    doc_e = fitz.open()
    doc_e.new_page()
    doc_e.save(str(empty_pdf))
    doc_e.close()
    schema_e, units_e = parse_pdf_document(str(empty_pdf))
    assert schema_e["parse_status"] == "NO_TEXT"
    assert units_e == []
    assert reader.run({"retrieved_docs": [], "pdf_paths": [str(empty_pdf)]})["source_units"] == []

    # 3. Corrupted PDF -> PARSING_FAILED, [] (never raw binary SourceUnit!)
    bad_pdf = tmp_path / "corrupted.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\nCORRUPT_BINARY_STREAM_DATA")
    schema_b, units_b = parse_pdf_document(str(bad_pdf))
    assert schema_b["parse_status"] == "PARSING_FAILED"
    assert "error" in schema_b
    assert units_b == []
    assert reader.run({"retrieved_docs": [], "pdf_paths": [str(bad_pdf)]})["source_units"] == []

    # 4. Non-PDF binary file -> PARSING_FAILED, []
    bin_file = tmp_path / "not_a_pdf.bin"
    bin_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\xfd")
    schema_bin, units_bin = parse_pdf_document(str(bin_file))
    assert schema_bin["parse_status"] == "PARSING_FAILED"
    assert units_bin == []


def test_t3_a2_and_b1_bm25_logger_and_inline_citations(tmp_path):
    """TASK 003 A2 & B1: Real FTS5, SimpleBM25 (success + safe error logging), RRF, and strict inline citations."""
    corpus = [
        {"id": "d1", "doc_id": "docA", "text": "LoRA uses low-rank matrix decomposition for fine-tuning."},
        {"id": "d2", "doc_id": "docA", "text": "QLoRA quantizes the base model to 4-bit NormalFloat."},
        {"id": "d3", "doc_id": "docB", "text": "Unrelated topic about database indexing and SQLite."},
    ]

    fts = SQLiteFTS5Searcher(db_path=str(tmp_path / "fts_test.db"))
    fts.fit(corpus)
    fts_res = fts.search("low-rank matrix decomposition", top_k=2)
    assert len(fts_res) >= 1

    bm25 = SimpleBM25()
    bm25.fit(corpus)
    bm25_res = bm25.search("4-bit NormalFloat", top_k=2)
    assert len(bm25_res) >= 1
    assert bm25_res[0]["id"] == "d2"

    # A2: expand_bilingual_tokens failure logs safely and still returns BM25 results (no NameError!)
    with patch("utils.bilingual.expand_bilingual_tokens", side_effect=RuntimeError("boom")):
        res_err = bm25.search("NormalFloat", top_k=2)
        assert len(res_err) >= 1

    fused = reciprocal_rank_fusion([fts_res, bm25_res], weights=[1.0, 1.0])
    assert len(fused) == 2

    # B1: Inline citation correctness
    units = [
        {"id": "u1", "doc_id": "docA", "text": "LoRA uses low-rank matrix decomposition for fine-tuning."},
        {"id": "u2", "doc_id": "docA", "text": "QLoRA quantizes the base model to 4-bit NormalFloat."},
    ]
    # 1. Supporting source -> attaches [1]
    cited = ensure_inline_citations("LoRA uses low-rank matrix decomposition for fine-tuning.", units, [])
    assert cited.endswith("[1]")
    # 2. Already has valid citation -> preserved, not duplicated
    already = ensure_inline_citations("LoRA uses low-rank matrix decomposition [1].", units, [])
    assert already.count("[1]") == 1
    # 3. Non-existent index [99] -> stripped
    bad_idx = ensure_inline_citations("LoRA uses low-rank matrix decomposition [99].", units, [])
    assert "[99]" not in bad_idx
    # 4. Unrelated claim with no supporting source -> NO citation attached
    unrelated = ensure_inline_citations("Quantum computing uses superconducting qubits for entanglement.", units, [])
    assert "[1]" not in unrelated and "[2]" not in unrelated
    # 5. Empty/no sources -> unchanged
    assert ensure_inline_citations("Some answer text here for testing.", [], []) == "Some answer text here for testing."
    assert ensure_inline_citations("Some answer text here for testing.", [{"id": "u1", "text": ""}], []) == "Some answer text here for testing."
    # 6. Multi-paragraph: only supported paragraph gets citation, mapped to correct source index [2]
    multi = (
        "QLoRA quantizes the base model to 4-bit NormalFloat efficiently.\n\n"
        "Completely unrelated paragraph about astrophysics and black holes."
    )
    multi_cited = ensure_inline_citations(multi, units, [])
    paras = multi_cited.split("\n\n")
    assert "[2]" in paras[0]
    assert "[1]" not in paras[1] and "[2]" not in paras[1]
