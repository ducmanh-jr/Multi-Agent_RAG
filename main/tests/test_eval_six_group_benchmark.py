# -*- coding: utf-8 -*-
"""
Automated Verification Suite for the Unified 6-Group Evaluation & Blind/Holdout Benchmark Framework.
Runs 100% deterministically offline (zero live external API spend).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from core.token_usage import TOKEN_USAGE_ACTION
from core.worker_observations import PROVIDER_INFERENCE_ACTION
from eval.blind_holdout_dataset import (
    DEFAULT_HOLDOUT_PATH,
    audit_holdout_disjointness,
    load_holdout_dataset,
    validate_holdout_corpus,
)
from eval.run_real_llm_benchmark import run_benchmark_configuration, run_six_group_benchmark
from eval.six_group_metrics import (
    FIVE_VERIFICATION_STATES,
    aggregate_six_group_records,
    build_blind_pairwise_packets,
    cluster_bootstrap_ci95,
    compute_verification_status_metrics,
    evaluate_case_six_groups,
    score_abstention_group,
    score_grounding_group,
    score_latency_token_group,
    score_reasoning_group,
    score_retrieval_group,
)


# ---------------------------------------------------------------------------
# 1. Sealed Real-PDF Holdout Validation & Zero-Leakage Disjointness Audit
# ---------------------------------------------------------------------------

def test_blind_holdout_v1_physically_valid_and_strictly_disjoint():
    dataset = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    validation = validate_holdout_corpus(dataset)
    assert validation["valid"] is True
    assert validation["document_count"] == 11
    assert validation["case_count"] == 30
    assert validation["verified_anchors"] >= 35

    disjoint = audit_holdout_disjointness(dataset)
    assert disjoint["disjoint"] is True
    assert disjoint["overlapping_documents"] == []
    assert disjoint["overlapping_questions"] == []
    assert disjoint["prior_documents_checked"] >= 5
    assert disjoint["prior_questions_checked"] >= 150

    # Verify all 6 categories and all 5 VerificationStatus targets are represented
    categories = {c["category"] for c in dataset["cases"]}
    assert categories == {
        "single_hop_fact",
        "multi_hop_synthesis",
        "cross_doc_comparison",
        "equation_and_derived",
        "abstention_trap",
        "verification_5state_probe",
    }
    expected_statuses = {c["expected_verification_status"] for c in dataset["cases"]}
    assert expected_statuses == set(FIVE_VERIFICATION_STATES)


# ---------------------------------------------------------------------------
# 2. Unit Tests Across All 6 Canonical Metric Groups
# ---------------------------------------------------------------------------

def test_six_group_metrics_retrieval_grounding_reasoning_abstention_and_5state_f1():
    # Retrieval group
    case = {
        "id": "t_multi",
        "category": "cross_doc_comparison",
        "language": "en",
        "doc_family": "ir_pair",
        "documents": ["dpr-2004.04906v3.pdf", "fid-2007.01282v1.pdf"],
        "required_documents": ["dpr-2004.04906v3.pdf", "fid-2007.01282v1.pdf"],
        "question": "Compare Fusion-in-Decoder and DPR on NaturalQuestions.",
        "gold_sources": [
            {"document": "dpr-2004.04906v3.pdf", "page": 5, "grade": 2},
            {"document": "fid-2007.01282v1.pdf", "page": 3, "grade": 2},
        ],
        "gold_facts": ["78.4", "51.4"],
        "required_entities": ["78.4", "51.4"],
        "expected_comparative_pairs": [["Fusion-in-Decoder", "DPR"]],
        "expected_derived_values": [{"value": 9.9, "unit": "pp", "tol": 0.2}],
        "is_unanswerable": False,
        "expected_verification_status": "SUPPORTED",
    }
    state_ok = {
        "retrieved_docs": [
            {"id": "u1", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "text": "Single DPR achieves 78.4 Top-20 on NQ.", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "abc1"},
            {"id": "u2", "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "text": "Fusion-in-Decoder (large) achieves 51.4 vs DPR 41.5 on NaturalQuestions (+9.9 pp).", "extraction_method": "pdfplumber_table", "confidence": 0.95, "context_hash": "abc2"},
        ],
        "source_units": [
            {"id": "u1", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "text": "Single DPR achieves 78.4 Top-20 on NQ.", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "abc1"},
            {"id": "u2", "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "text": "Fusion-in-Decoder (large) achieves 51.4 vs DPR 41.5 on NaturalQuestions (+9.9 pp).", "extraction_method": "pdfplumber_table", "confidence": 0.95, "context_hash": "abc2"},
        ],
        "evidence_spans": [
            {"id": "s1", "source_unit_id": "u1", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "quote": "Single DPR achieves 78.4 Top-20 on NQ."},
            {"id": "s2", "source_unit_id": "u2", "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "quote": "Fusion-in-Decoder (large) achieves 51.4 vs DPR 41.5 on NaturalQuestions (+9.9 pp)."},
        ],
        "written_report_data": {
            "answer": "Single DPR reaches 78.4 Top-20 [1], while Fusion-in-Decoder outperforms DPR with 51.4 vs 41.5 (+9.9 pp) on NaturalQuestions [2].",
            "references": [
                {"ref_id": 1, "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "evidence_id": "s1"},
                {"ref_id": 2, "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "evidence_id": "s2"},
            ],
            "verification_status": "SUPPORTED",
        },
        "verification_status": "SUPPORTED",
        "reasoning_trace": [
            {"action": "agent_handoff", "sender": "fact_checker", "recipient": "retrieval", "status": "approved"},
        ],
    }

    ret = score_retrieval_group(case, state_ok)
    assert ret["recall_at_5"] == 1.0
    assert ret["document_coverage"] == 1.0
    assert ret["entity_numeric_coverage"] == 1.0

    rec = evaluate_case_six_groups(
        case,
        state_ok,
        elapsed_s=1.25,
        token_events=[
            {"action": TOKEN_USAGE_ACTION, "status": "reported", "agent": "summarizer", "model": "gemini-3.5-flash-lite", "input_tokens": 2000, "output_tokens": 500, "total_tokens": 2500},
        ],
        obs_events=[
            {"action": PROVIDER_INFERENCE_ACTION, "served_model": "gemini-3.5-flash-lite", "status": "ok"},
        ],
    )
    assert rec["extraction"]["evidence_unit_schema_completeness"] == 1.0
    assert rec["grounding"]["hallucination"] is False
    assert rec["grounding"]["verification_status_exact_match"] == 1.0
    assert rec["reasoning"]["multihop_fact_recall"] == 1.0
    assert rec["reasoning"]["comparative_direction_accuracy"] == 1.0
    assert rec["reasoning"]["cross_doc_attribution_accuracy"] == 1.0
    assert rec["reasoning"]["derived_math_accuracy"] == 1.0
    assert rec["reasoning"]["task_success"] is True
    assert rec["abstention"]["answerable_over_refusal_rate"] == 0.0
    assert rec["latency_token"]["token_accounting_source"] == "provider_reported"
    assert rec["latency_token"]["total_tokens"] == 2500
    assert rec["latency_token"]["estimated_cost_usd"] > 0.0
    assert rec["latency_token"]["handoff_efficiency"] == 1.0
    assert rec["latency_token"]["used_fallback"] is False

    # Reversed comparative direction must be penalized (0.0)
    state_reversed = {
        **state_ok,
        "written_report_data": {
            **state_ok["written_report_data"],
            "answer": "DPR outperforms Fusion-in-Decoder on NaturalQuestions (51.4 vs 78.4) [1] [2].",
        },
    }
    gr_rev = score_grounding_group(case, state_reversed)
    ab_rev = score_abstention_group(case, state_reversed)
    rs_rev = score_reasoning_group(case, state_reversed, grounding=gr_rev, abstention=ab_rev)
    assert rs_rev["comparative_direction_accuracy"] == 0.0

    # Abstention trap: clean non-leaky refusal vs leaky refusal with forbidden term / fabricated number
    trap_case = {
        "id": "t_trap",
        "category": "abstention_trap",
        "question": "What Bitcoin volatility coefficient is reported?",
        "is_unanswerable": True,
        "forbidden_terms": ["Bitcoin"],
        "expected_verification_status": "INSUFFICIENT_EVIDENCE",
    }
    clean_refusal = score_abstention_group(
        trap_case,
        {
            "answer": "Based on the selected documents, the requested information is not mentioned in the provided sources.",
            "verification_status": "INSUFFICIENT_EVIDENCE",
        },
    )
    assert clean_refusal["abstention_accuracy"] == 1.0
    assert clean_refusal["non_leaky_refusal"] == 1.0
    assert clean_refusal["justified_abstention_status_accuracy"] == 1.0

    leaky_refusal = score_abstention_group(
        trap_case,
        {
            "answer": "Insufficient evidence, though Bitcoin volatility is roughly 42.5%.",
            "verification_status": "PARTIAL_EVIDENCE",
        },
    )
    assert leaky_refusal["non_leaky_refusal"] == 0.0
    assert leaky_refusal["justified_abstention_status_accuracy"] == 0.0

    # 5-State VerificationStatus 5x5 Confusion Matrix & Macro-F1
    v5 = compute_verification_status_metrics([
        ("SUPPORTED", "SUPPORTED"),
        ("CONTRADICTED", "CONTRADICTED"),
        ("PARTIAL_EVIDENCE", "PARTIAL_EVIDENCE"),
        ("INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE"),
        ("VERIFICATION_FAILED", "VERIFICATION_FAILED"),
        ("SUPPORTED", "PARTIAL_EVIDENCE"),
    ])
    assert v5["total"] == 6
    assert v5["accuracy"] == round(5 / 6, 4)
    assert 0.7 < v5["macro_f1"] < 1.0
    assert v5["confusion_matrix"]["SUPPORTED"]["PARTIAL_EVIDENCE"] == 1


def test_cluster_bootstrap_and_blind_pairwise_packets():
    rec_a1 = {
        "case_id": "c1", "category": "single_hop_fact", "doc_family": "fam_a", "question": "Q1", "answer_preview": "A1",
        "grounding": {"hallucination": False, "verification_status_exact_match": 1.0, "strict_groundedness": 1.0, "predicted_verification_status": "SUPPORTED"},
        "reasoning": {"task_success": True, "task_success_rate": 1.0, "multihop_fact_recall": 1.0},
    }
    rec_a2 = {
        "case_id": "c2", "category": "single_hop_fact", "doc_family": "fam_b", "question": "Q2", "answer_preview": "A2",
        "grounding": {"hallucination": False, "verification_status_exact_match": 1.0, "strict_groundedness": 0.9, "predicted_verification_status": "SUPPORTED"},
        "reasoning": {"task_success": True, "task_success_rate": 1.0, "multihop_fact_recall": 1.0},
    }
    rec_b1 = {
        **rec_a1,
        "answer_preview": "B1 wrong",
        "grounding": {"hallucination": True, "verification_status_exact_match": 0.0, "strict_groundedness": 0.2, "predicted_verification_status": "PARTIAL_EVIDENCE"},
        "reasoning": {"task_success": False, "task_success_rate": 0.0, "multihop_fact_recall": 0.0},
    }
    rec_b2 = dict(rec_a2)

    ci = cluster_bootstrap_ci95([rec_a1, rec_b1, rec_a2], lambda r: r["reasoning"]["task_success_rate"], n_boot=200, seed=7)
    assert ci["n"] == 3 and ci["clusters"] == 2
    assert 0.0 <= ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"] <= 1.0

    packets, sc = build_blind_pairwise_packets("hub", [rec_a1, rec_a2], "pipeline", [rec_b1, rec_b2], seed=42)
    assert len(packets) == 2
    assert sc["wins_a"] == 1 and sc["wins_b"] == 0 and sc["ties"] == 1
    assert sc["win_rate_a_excluding_ties"] == 1.0
    assert sc["non_loss_rate_a"] == 1.0
    assert all("candidate_left" in p and "candidate_right" in p and "_blind_key" in p for p in packets)


# ---------------------------------------------------------------------------
# 3. End-to-End Offline & Mocked Live-LLM Runner Verification
# ---------------------------------------------------------------------------

def test_offline_runner_generates_six_group_artifacts_without_oracle(tmp_path):
    out_dir = tmp_path / "eval_out"
    report = run_six_group_benchmark(
        modes=["cpu_min"],
        architectures=["pipeline", "hub"],
        limit=6,  # 1 stratified case from each of the 6 categories
        include_extraction_suite=True,
        max_reflection_loops=0,
        output_dir=out_dir,
    )
    assert report["manifest"]["evaluation_mode"] == "offline_deterministic_ci"
    assert report["manifest"]["uses_oracle_gold"] is False
    assert report["manifest"]["disjointness_audit"]["disjoint"] is True
    assert report["manifest"]["evaluated_case_count"] == 6
    assert report["hard_extraction_suite"]["two_col_order_accuracy"] == 1.0

    for key in ("cpu_min__pipeline", "cpu_min__hub"):
        assert key in report["configurations"]
        groups = report["configurations"][key]["summary"]["groups"]
        assert set(groups.keys()) == {
            "1_retrieval",
            "2_extraction",
            "3_grounding",
            "4_reasoning",
            "5_abstention",
            "6_latency_token",
        }
        assert groups["6_latency_token"]["token_accounting_sources"] == ["estimated_offline"]

    assert (out_dir / "benchmark_6groups_report.json").is_file()
    assert (out_dir / "benchmark_6groups_report.md").is_file()
    assert (out_dir / "blind_pairwise_packets.jsonl").is_file()
    md_text = (out_dir / "benchmark_6groups_report.md").read_text(encoding="utf-8")
    assert "Ma trận Nhầm lẫn 5 Trạng thái" in md_text
    assert "uses_oracle_gold=False" in md_text


def test_live_llm_mode_enforces_token_accounting_and_cost_budget_guard():
    dataset = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    # Take 2 answerable cases
    two_cases = [c for c in dataset["cases"] if c["category"] == "single_hop_fact"][:2]

    class _FakeLiveGraph:
        def invoke(self, state):
            return {
                "answer": "GW150914 frequency range is 35 to 250 Hz with SNR 24 and significance 5.1 sigma [1].",
                "retrieved_docs": [
                    {"id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "text": "35 to 250 Hz SNR 24 5.1", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "h1"}
                ],
                "source_units": [
                    {"id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "text": "35 to 250 Hz SNR 24 5.1", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "h1"}
                ],
                "evidence_spans": [
                    {"id": "s1", "source_unit_id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "quote": "35 to 250 Hz SNR 24 5.1"}
                ],
                "written_report_data": {
                    "answer": "GW150914 frequency range is 35 to 250 Hz with SNR 24 and significance 5.1 sigma [1].",
                    "references": [{"ref_id": 1, "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "evidence_id": "s1"}],
                    "verification_status": "SUPPORTED",
                },
                "verification_status": "SUPPORTED",
                "reasoning_trace": [
                    {
                        "action": TOKEN_USAGE_ACTION,
                        "status": "reported",
                        "agent": "summarizer",
                        "provider": "gemini",
                        "model": "gemini-2.5-pro",
                        "input_tokens": 100_000,
                        "output_tokens": 20_000,
                        "total_tokens": 120_000,
                    },
                    {
                        "action": PROVIDER_INFERENCE_ACTION,
                        "agent": "summarizer",
                        "provider": "gemini",
                        "requested_model": "gemini-2.5-pro",
                        "served_model": "gemini-2.5-pro",
                        "status": "ok",
                    },
                ],
            }

    # Cost of 100k input ($0.125) + 20k output ($0.20) on gemini-2.5-pro = $0.325 -> caps after case 1 at max_cost_usd=0.20!
    with patch("eval.run_real_llm_benchmark.build_research_rag_graph", return_value=_FakeLiveGraph()):
        cfg = run_benchmark_configuration(
            mode="gemini",
            architecture="hub",
            dataset=dataset,
            cases=two_cases,
            live_llm=True,
            max_cost_usd=0.20,
        )

    assert cfg["live_llm"] is True
    assert cfg["budget_stopped"] is True
    assert "max_cost_usd_reached" in (cfg["budget_stop_reason"] or "")
    assert len(cfg["records"]) == 1
    lt = cfg["summary"]["groups"]["6_latency_token"]
    assert lt["token_accounting_sources"] == ["provider_reported"]
    assert lt["total_tokens"] == 120_000
    assert lt["estimated_cost_usd_total"] == pytest.approx(0.325, abs=1e-4)
    assert "gemini-2.5-pro" in lt["served_models"]
