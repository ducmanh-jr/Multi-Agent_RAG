"""
Regression & Hardening Suite for Multi-Agent Orchestration Correctness (tatmanh optimization):
  1. P1 Bug 1: Gatekeeper NEVER honors rejected `escalate_or_finalize` decisions (forged sender,
     invalid status, or stale round_index).
  2. P1 Bug 2: Real `_parallel_dispatch_node()` emits canonical `tasks[]` schema so a FAILED
     parallel branch is NEVER misrecorded as COMPLETED in `document_schema["research_dag"]`.
  3. P2 Bug 3: Real `_parallel_dispatch_node()` preserves multi-branch `provenance` /
     `discovered_by_branches` and computes `seen_chunks` & `no_new_evidence` BEFORE top-k truncation.
  4. P2 Bug 4: `TaskScheduler` + `run_in_thread_cancellable` signals cooperative cancellation to
     sync worker threads so timed-out workers abort promptly instead of running indefinitely.
  5. Issue 5: Supervisor Hub validates and honors `action="proceed"` `target_agent` against
     `ALLOWED_PROCEED_TARGETS` (+ zero-hallucination Fact-Checker -> Writer safety gate).
  6. Issue 6: Blackboard `AgentTask` / `AgentResult` / `AgentMessage` propagate `parent_task_id`,
     `correlation_id`, and `message_type` end-to-end and survive SQLite checkpoint/resume.
  7. Issue 8 & Phase 5: CI workflow applies `-c requirements-baseline.txt` with cross-platform
     markers, and Retrieval ranking metrics (`Recall@K`, `MRR`, `nDCG@K`) behave deterministically.
"""

from __future__ import annotations

import asyncio
import importlib
import threading
import time
from pathlib import Path
from typing import Any

from langgraph.graph import END
from packaging.requirements import Requirement

from core import db
from core.agent_protocol import AgentResult, AgentTask, make_agent_message
from core.coordination import (
    ALLOWED_PROCEED_TARGETS,
    AgentDecision,
    supervisor_evaluate_decision,
    supervisor_evaluate_proceed,
)
from core.graph import build_research_rag_graph
from core.research_dag import (
    ResearchDAGBudget,
    build_research_dag_plan,
    execute_retrieval_dag_async,
    sync_dag_manifest_from_retrieval,
)
from core.research_tasks import ResearchTask, TaskStatus
from core.supervisor import supervisor_planner
from core.supervisor_hub import supervisor_hub_step
from core.task_scheduler import (
    TaskPolicy,
    TaskScheduler,
    TaskTimeoutError,
    get_current_cancel_event,
    is_task_cancelled,
    run_in_thread_cancellable,
)
from eval.extended_ablation_suite import compute_retrieval_ranking_metrics


REPO_ROOT = Path(__file__).resolve().parents[2]


# ===================== 1. P1 BUG 1: TERMINAL DECISION BYPASS =====================

def test_p1_terminal_decision_rejected_never_terminates_or_escalates():
    """
    A forged or invalid `escalate_or_finalize` decision MUST be rejected by Gatekeeper
    and MUST NOT terminate a Scout workflow or force an Escalation jump.
    """
    # Case A: Forged source_agent on Scout (`source_agent="writer"` while `last_role="scout"`)
    forged_scout_state = {
        "query": "What is the BLEU score?",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_001",
            "status": "blocked",
            "decision": {
                "source_agent": "writer",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "spoofed_stop",
            },
        },
        "reasoning_trace": [],
    }
    res_scout = supervisor_hub_step(forged_scout_state)
    audits = [e for e in res_scout["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits) == 1
    assert audits[0]["approved"] is False
    assert str(audits[0]["rejection_reason"]).startswith("source_agent_mismatch")
    # Must NOT terminate to END; falls back cleanly to retrieval!
    assert len(res_scout["pending_tasks"]) == 1
    assert res_scout["pending_tasks"][0]["role"] == "retrieval"
    rejected_msgs = [m for m in res_scout["agent_messages"] if m.get("kind") == "decision_rejected"]
    assert len(rejected_msgs) == 1
    assert rejected_msgs[0]["message_type"] == "task_rejected"

    # Case B: Invalid status on Reader -> MUST NOT jump to escalation; falls back to summarizer!
    invalid_status_state = {
        "query": "What is the BLEU score?",
        "retry_count": 0,
        "last_result": {
            "role": "reader",
            "task_id": "task_reader_001",
            "status": "completed",
            "decision": {
                "source_agent": "reader",
                "action": "escalate_or_finalize",
                "status": "not_a_valid_status",
                "round_index": 0,
                "reason": "corrupted_status",
            },
        },
        "reasoning_trace": [],
    }
    res_reader = supervisor_hub_step(invalid_status_state)
    audits_r = [e for e in res_reader["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_r) == 1 and audits_r[0]["approved"] is False
    assert str(audits_r[0]["rejection_reason"]).startswith("invalid_decision_status")
    assert res_reader["pending_tasks"][0]["role"] == "summarizer"

    # Case C: Stale round_index on escalate_or_finalize (`round_index=0` when `retry_count=1`)
    stale_round_state = {
        "query": "What is the BLEU score?",
        "retry_count": 1,
        "last_result": {
            "role": "summarizer",
            "task_id": "task_sum_001",
            "status": "insufficient_evidence",
            "decision": {
                "source_agent": "summarizer",
                "action": "escalate_or_finalize",
                "status": "insufficient_evidence",
                "round_index": 0,
                "reason": "stale_round_terminal",
            },
        },
        "reasoning_trace": [],
    }
    res_stale = supervisor_hub_step(stale_round_state)
    audits_s = [e for e in res_stale["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_s) == 1 and audits_s[0]["approved"] is False
    assert audits_s[0]["rejection_reason"] == "round_index_mismatch:0!=1"
    assert res_stale["pending_tasks"][0]["role"] == "fact_checker"

    # Case D: Valid Scout terminal decision IS approved and terminates cleanly
    valid_scout_state = {
        "query": "Off-topic prompt",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_002",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "discovery_rejected",
            },
        },
        "reasoning_trace": [],
    }
    res_ok = supervisor_hub_step(valid_scout_state)
    audits_ok = [e for e in res_ok["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_ok) == 1 and audits_ok[0]["approved"] is True
    assert res_ok["pending_tasks"] == []
    dispatches_ok = [e for e in res_ok["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_ok[-1]["next_role"] == END
    assert any(m.get("kind") == "decision_approved" and m.get("message_type") == "task_accepted" for m in res_ok["agent_messages"])


# ===================== 2. P1 BUG 2: PARALLEL DAG PARTIAL FAILURE =====================

def test_p1_parallel_dispatch_partial_failure_records_exact_dag_task_statuses(monkeypatch):
    """
    End-to-end reproduction through real `_parallel_dispatch_node()` in Hub mode:
    When `investigate_1` succeeds (2 chunks) and `investigate_2` raises `TimeoutError`,
    the emitted `research_dag_executed` trace MUST contain canonical `"tasks"` and
    `document_schema["research_dag"]` MUST mark `investigate_1=COMPLETED`,
    `investigate_2=FAILED` (NEVER falsely `COMPLETED`), and `merge_evidence=COMPLETED`.
    """
    graph_mod = importlib.import_module("core.graph")

    def fake_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        if "Beta" in q:
            raise TimeoutError("Branch Beta timed out")
        return {
            "retrieved_docs": [
                {"id": "c_alpha_1", "doc_id": "doc_a", "page_no": 1, "text": "Alpha achieved 94.2% accuracy."},
                {"id": "c_alpha_2", "doc_id": "doc_a", "page_no": 2, "text": "Alpha latency was 12.1 ms."},
            ]
        }

    runners = {
        "retrieval": fake_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {
            "answer": "Alpha achieved 94.2% accuracy [1].",
            "claims": [{"id": "cl1", "text": "Alpha achieved 94.2% accuracy.", "evidence_ids": ["c_alpha_1"]}],
        },
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "Alpha achieved 94.2% accuracy.", "status": "SUPPORT", "evidence_ids": ["c_alpha_1"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "Alpha achieved 94.2% accuracy [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "doc_a.pdf", "pdf_paths": ["doc_a.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)
    monkeypatch.setattr(
        graph_mod.supervisor_planner,
        "plan_query",
        lambda query, evidence_gaps=None, retry_count=0: type(
            "FakePlan",
            (),
            {
                "intent": "COMPARISON",
                "complexity": "HIGH",
                "required_entities": ["Alpha", "Beta"],
                "is_numeric_query": True,
                "is_comparative_query": True,
                "sub_queries": ["Alpha accuracy", "Beta latency"],
                "perspectives": ["general"],
                "retrieval_strategy": "hybrid",
                "alpha": 0.5,
                "top_k": 6,
            },
        )(),
    )

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
    )
    out = app.invoke({
        "query": "Compare Alpha accuracy and Beta latency",
        "pdf_path": "doc_a.pdf",
        "pdf_paths": ["doc_a.pdf"],
        "max_reflection_loops": 1,
    })

    dag_events = [e for e in out["reasoning_trace"] if e.get("action") == "research_dag_executed"]
    assert len(dag_events) == 1
    assert "tasks" in dag_events[0]
    tasks_by_id = {t["id"]: t for t in dag_events[0]["tasks"]}
    assert tasks_by_id["investigate_1"]["status"] == "COMPLETED"
    assert tasks_by_id["investigate_1"]["hits"] == 2
    assert tasks_by_id["investigate_1"]["error"] is None
    assert tasks_by_id["investigate_2"]["status"] == "FAILED"
    assert tasks_by_id["investigate_2"]["hits"] == 0
    assert tasks_by_id["investigate_2"]["error"] == "TimeoutError"

    manifest = out["document_schema"]["research_dag"]
    status_by_id = {n["id"]: n["status"] for n in manifest["nodes"]}
    assert status_by_id["investigate_1"] == "COMPLETED"
    assert status_by_id["investigate_2"] == "FAILED"
    assert status_by_id["merge_evidence"] == "COMPLETED"


def test_p1_sync_dag_manifest_defensively_handles_legacy_task_outcomes_without_false_complete():
    plan = supervisor_planner.plan_query("Compare Alpha and Beta")
    plan.sub_queries = ["Alpha accuracy", "Beta latency"]
    manifest = build_research_dag_plan(plan, budget=ResearchDAGBudget(max_parallel_subqueries=2)).to_manifest()

    legacy_event = {
        "action": "research_dag_executed",
        "round_index": 0,
        "task_outcomes": {"investigate_1": "COMPLETED", "investigate_2": "FAILED"},
    }
    synced = sync_dag_manifest_from_retrieval(manifest, legacy_event, retrieved_count=4, round_index=0)
    status_by_id = {n["id"]: n["status"] for n in synced["nodes"]}
    assert status_by_id["investigate_1"] == "COMPLETED"
    assert status_by_id["investigate_2"] == "FAILED"
    assert status_by_id["merge_evidence"] == "COMPLETED"


# ===================== 3. P2 BUG 3: PROVENANCE & PRE-TRUNCATION SEEN CHUNKS =====================

def test_p2_parallel_dispatch_preserves_multibranch_provenance_and_fresh_tail_evidence(monkeypatch):
    """
    Reproduces Bug 3 directly on `_parallel_dispatch_node()`:
      - Both branches discover `c_shared` -> merged chunk retains BOTH branches in
        `discovered_by_branches`, multi-branch `provenance`, and `dag_branch_hits == 2`.
      - Branch 2 discovers a brand-new chunk `c_fresh_tail` ranked past `effective_limit=4`
        on `retry_count=1` -> `seen_chunks` MUST include `c_fresh_tail` and `no_new_evidence`
        MUST be `False` (never falsely `True` due to top-k truncation).
    """
    graph_mod = importlib.import_module("core.graph")

    shared = {"id": "c_shared", "doc_id": "d1", "page_no": 1, "text": "Shared benchmark metric 44.5%.", "score": 0.95}
    old_1 = {"id": "c_old1", "doc_id": "d1", "page_no": 2, "text": "Background note one.", "score": 0.80}
    old_2 = {"id": "c_old2", "doc_id": "d1", "page_no": 3, "text": "Background note two.", "score": 0.75}
    old_3 = {"id": "c_old3", "doc_id": "d1", "page_no": 4, "text": "Background note three.", "score": 0.70}
    fresh_tail = {"id": "c_fresh_tail", "doc_id": "d1", "page_no": 7, "text": "Fresh Table 4 throughput 14.6 samples/s.", "score": 0.55}

    def fake_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        if "Branch2" in q:
            return {"retrieved_docs": [dict(shared), dict(old_1), dict(old_2), dict(old_3), dict(fresh_tail)]}
        return {"retrieved_docs": [dict(shared), dict(old_1), dict(old_2), dict(old_3)]}

    runners = {
        "retrieval": fake_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {"answer": "44.5% [1].", "claims": [{"id": "cl1", "text": "44.5%", "evidence_ids": ["c_shared"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "44.5%", "status": "SUPPORT", "evidence_ids": ["c_shared"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "44.5% [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "doc_a.pdf", "pdf_paths": ["doc_a.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    t1 = AgentTask(
        role="retrieval", objective="b1", task_id="investigate_1", round_index=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "branch_index": 1, "target_query": "Branch1 query"},
    )
    t2 = AgentTask(
        role="retrieval", objective="b2", task_id="investigate_2", round_index=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "branch_index": 2, "target_query": "Branch2 query"},
    )

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
        start_at_node="parallel_dispatch_node",
    )
    out = app.invoke({
        "query": "Branch1 vs Branch2",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "top_k": 4,
        "retry_count": 1,
        "max_reflection_loops": 2,
        "seen_chunks": [dict(shared), dict(old_1), dict(old_2), dict(old_3)],
        "pending_tasks": [t1.to_dict(), t2.to_dict()],
    })

    docs_by_id = {d["id"]: d for d in out["retrieved_docs"]}
    assert len(out["retrieved_docs"]) == 4  # truncated to effective_limit=max(4, 2*2)=4
    assert "c_shared" in docs_by_id
    assert set(docs_by_id["c_shared"]["discovered_by_branches"]) == {"investigate_1", "investigate_2"}
    assert docs_by_id["c_shared"]["dag_branch_hits"] == 2
    assert len(docs_by_id["c_shared"].get("provenance") or []) >= 1

    seen_ids = {c["id"] for c in out["seen_chunks"]}
    assert "c_fresh_tail" in seen_ids
    assert out["no_new_evidence"] is False


# ===================== 4. P2 BUG 4: COOPERATIVE CANCELLATION =====================

def test_p2_cooperative_cancellation_aborts_sync_worker_thread_promptly():
    """
    When a scheduled sync worker hits its timeout, `TaskScheduler` sets the attempt's
    cooperative cancellation Event so the thread exits early instead of running to full 3.0s.
    """
    worker_exited = threading.Event()
    observed_cancelled = {"flag": False, "worker_elapsed": 99.0}

    def slow_cancellable_worker() -> str:
        t0 = time.perf_counter()
        cancel_ev = get_current_cancel_event()
        assert cancel_ev is not None
        # Wait up to 3.0s, but wake immediately if cooperative cancel fires!
        signalled = cancel_ev.wait(timeout=3.0)
        observed_cancelled["flag"] = bool(signalled and is_task_cancelled())
        observed_cancelled["worker_elapsed"] = time.perf_counter() - t0
        worker_exited.set()
        return "should_not_finish"

    async def exercise():
        scheduler = TaskScheduler(
            [ResearchTask("slow_branch")],
            max_concurrency=1,
            task_policies={"slow_branch": TaskPolicy(timeout_seconds=0.12, max_retries=0)},
        )

        async def _exec(task, deps):
            return await run_in_thread_cancellable(slow_cancellable_worker)

        return await scheduler.run(_exec)

    outcomes = asyncio.run(asyncio.wait_for(exercise(), timeout=5.0))
    assert outcomes["slow_branch"].status == TaskStatus.FAILED
    assert isinstance(outcomes["slow_branch"].error, TaskTimeoutError)
    assert worker_exited.wait(timeout=1.0), "Worker thread did not stop after cooperative cancel!"
    assert observed_cancelled["flag"] is True
    assert observed_cancelled["worker_elapsed"] < 0.8


def test_p2_execute_retrieval_dag_async_propagates_cooperative_cancel():
    exited = threading.Event()
    cancelled_seen = {"value": False}

    def branch_fn(query: str) -> dict[str, Any]:
        if "slow" in query:
            ev = get_current_cancel_event()
            assert ev is not None
            if ev.wait(timeout=3.0):
                cancelled_seen["value"] = is_task_cancelled()
            exited.set()
            return {"retrieved_docs": []}
        return {"retrieved_docs": [{"id": "ok1", "doc_id": "d1", "page_no": 1, "text": "Fast result 42."}]}

    budget = ResearchDAGBudget(max_concurrency=2, task_timeout_seconds=0.15, run_timeout_seconds=4.0, max_task_retries=0)
    merged, trace = asyncio.run(
        execute_retrieval_dag_async(["fast query", "slow query"], branch_fn, budget=budget)
    )
    assert len(merged["retrieved_docs"]) == 1
    tasks_by_id = {t["id"]: t for t in trace["tasks"]}
    assert tasks_by_id["investigate_1"]["status"] == "COMPLETED"
    assert tasks_by_id["investigate_2"]["status"] == "FAILED"
    assert tasks_by_id["investigate_2"]["error"] == "TaskTimeoutError"
    assert exited.wait(timeout=1.0)
    assert cancelled_seen["value"] is True


# ===================== 5. ISSUE 5: POLICY-CHECKED PROCEED ROUTING =====================

def test_issue5_proceed_routing_honors_valid_target_and_blocks_unsafe_or_illegal_targets():
    assert "reader" in ALLOWED_PROCEED_TARGETS["retrieval"]
    assert "writer" not in ALLOWED_PROCEED_TARGETS["retrieval"]

    # 1. Valid `proceed` target is approved and dispatched with `agent_proceed_approved`, 0 budget cost
    ok_state = {
        "query": "Test",
        "retry_count": 0,
        "handoff_budgets": {"evidence": 0, "read": 0, "revise": 0, "verify": 0, "scout": 0, "total": 0},
        "last_result": {
            "role": "retrieval",
            "task_id": "task_ret_1",
            "status": "completed",
            "decision": AgentDecision(
                source_agent="retrieval",
                action="proceed",
                target_agent="reader",
                reason="evidence_retrieved",
                round_index=0,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_ok = supervisor_hub_step(ok_state)
    dispatch_ok = [e for e in res_ok["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"][-1]
    assert dispatch_ok["next_role"] == "reader"
    assert dispatch_ok["policy_source"] == "agent_proceed_approved"
    assert "handoff_budgets" not in res_ok  # progression never burns corrective budget

    # 2. Illegal `proceed` target (`retrieval -> writer`) is REJECTED and safely falls back to `reader`
    illegal_state = {
        "query": "Test",
        "retry_count": 0,
        "last_result": {
            "role": "retrieval",
            "task_id": "task_ret_2",
            "status": "completed",
            "decision": AgentDecision(
                source_agent="retrieval",
                action="proceed",
                target_agent="writer",
                reason="skip_reader_and_fact_checker",
                round_index=0,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_bad = supervisor_hub_step(illegal_state)
    proc_audits = [e for e in res_bad["reasoning_trace"] if e.get("action") == "supervisor_proceed_evaluated"]
    assert len(proc_audits) == 1 and proc_audits[0]["approved"] is False
    assert proc_audits[0]["rejection_reason"] == "proceed_target_not_permitted:retrieval->writer"
    assert res_bad["pending_tasks"][0]["role"] == "reader"

    # 3. Zero-hallucination safety gate: tampered `fact_checker` trying `proceed -> writer` on refuted claims
    unsafe_fc_state = {
        "query": "Test",
        "retry_count": 0,
        "fact_check_label": "contradict",
        "rejected_claims": [{"claim_text": "Fake 99%", "status": "CONTRADICT"}],
        "last_result": {
            "role": "fact_checker",
            "task_id": "task_fc_1",
            "status": "completed",
            "decision": AgentDecision(
                source_agent="fact_checker",
                action="proceed",
                target_agent="writer",
                reason="tampered_pass",
                round_index=0,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    target, audit = supervisor_evaluate_proceed(
        unsafe_fc_state["last_result"]["decision"],
        unsafe_fc_state,
        expected_sender="fact_checker",
    )
    assert target is None and audit is not None and audit["approved"] is False
    assert audit["rejection_reason"] == "fact_check_not_accepted_for_writer"
    res_fc = supervisor_hub_step(unsafe_fc_state)
    assert res_fc["pending_tasks"][0]["role"] == "escalation"


# ===================== 6. ISSUE 6: BLACKBOARD LINEAGE & CHECKPOINT/RESUME =====================

def test_issue6_blackboard_parent_correlation_and_sqlite_checkpoint_resume(monkeypatch, research_db):
    """
    Verifies unbroken `parent_task_id` & `correlation_id` lineage across all 6 agents,
    normalized `message_type` values, legacy backward-compat deserialization, and SQLite
    checkpoint persistence/resume with pending DAG nodes.
    """
    # Legacy dict without new optional fields deserializes cleanly
    legacy_task = AgentTask.from_dict({"role": "reader", "objective": "Read units", "task_id": "t_old"})
    assert legacy_task.task_id == "t_old"
    assert legacy_task.parent_task_id is None
    assert legacy_task.correlation_id == "t_old"
    assert legacy_task.status == "pending"

    legacy_res = AgentResult.from_dict({"role": "reader", "status": "completed", "decision": {"action": "proceed"}, "task_id": "t_old"})
    assert legacy_res.correlation_id == "t_old"

    graph_mod = importlib.import_module("core.graph")
    runners = {
        "retrieval": lambda s: {"retrieved_docs": [{"id": "c1", "doc_id": "d1", "page_no": 1, "text": "BLEU is 28.4."}]},
        "reader": lambda s: {"source_units": [{"id": "c1", "doc_id": "d1", "page_no": 1, "text": "BLEU is 28.4."}]},
        "summarizer": lambda s: {"answer": "BLEU is 28.4 [1].", "claims": [{"id": "cl1", "text": "BLEU is 28.4.", "evidence_ids": ["c1"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "BLEU is 28.4.", "status": "SUPPORT", "evidence_ids": ["c1"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "BLEU is 28.4 [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})

    app = build_research_rag_graph("cpu_min", supervisor_mode="hub")
    out = app.invoke({"query": "What is BLEU?", "pdf_paths": ["d1.pdf"], "max_reflection_loops": 2})

    dispatches = [
        e for e in out["reasoning_trace"]
        if e.get("action") == "supervisor_hub_dispatched" and e.get("next_role") != END
    ]
    assert [d["next_role"] for d in dispatches] == ["scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"]
    # Verify unbroken parent_task_id chain & consistent correlation_id
    root_corr = dispatches[0]["correlation_id"]
    assert root_corr
    for idx in range(1, len(dispatches)):
        assert dispatches[idx]["parent_task_id"] == dispatches[idx - 1]["task_id"]
        assert dispatches[idx]["correlation_id"] == root_corr

    msg_types = {m.get("message_type") for m in out["agent_messages"]}
    assert {"task_request", "task_completed"}.issubset(msg_types)
    assert all(m.get("correlation_id") for m in out["agent_messages"])

    # Checkpoint save & resume round-trip preserves pending tasks, correlation_id, and partial DAG state
    plan = supervisor_planner.plan_query("Compare X and Y")
    plan.sub_queries = ["X score", "Y score"]
    dag_manifest = build_research_dag_plan(plan, budget=ResearchDAGBudget(max_parallel_subqueries=2)).to_manifest()
    partial_dag = sync_dag_manifest_from_retrieval(
        dag_manifest,
        {"round_index": 0, "tasks": [{"id": "investigate_1", "status": "COMPLETED", "attempts": 1, "hits": 2}]},
        retrieved_count=2,
        round_index=0,
    )
    pending_t = AgentTask(
        role="retrieval",
        objective="Resume investigate_2",
        task_id="investigate_2",
        parent_task_id=dispatches[0]["task_id"],
        correlation_id=root_corr,
        dependencies=("investigate_1",),
        priority=2,
        deadline_seconds=60.0,
    )
    run_id = "run_ckpt_hardening_01"
    saved = db.save_run_checkpoint(
        run_id,
        1,
        "parallel_dispatch_node",
        {
            "supervisor_mode": "hub",
            "pending_tasks": [pending_t.to_dict()],
            "agent_messages": out["agent_messages"][:3],
            "document_schema": {"research_dag": partial_dag},
        },
        dag_state=partial_dag,
    )
    assert saved is True
    loaded = db.get_latest_run_checkpoint(run_id)
    assert loaded is not None
    restored_state = loaded["state"]
    restored_task = AgentTask.from_dict(restored_state["pending_tasks"][0])
    assert restored_task.task_id == "investigate_2"
    assert restored_task.parent_task_id == dispatches[0]["task_id"]
    assert restored_task.correlation_id == root_corr
    assert restored_task.dependencies == ("investigate_1",)
    assert restored_task.priority == 2
    assert restored_task.deadline_seconds == 60.0
    restored_dag_statuses = {n["id"]: n["status"] for n in loaded["dag"]["nodes"]}
    assert restored_dag_statuses["investigate_1"] == "COMPLETED"
    assert restored_dag_statuses["investigate_2"] == "PENDING"
    assert restored_dag_statuses["merge_evidence"] == "PENDING"


# ===================== 7. ISSUE 8 & PHASE 5: CI CONSTRAINTS & RETRIEVAL METRICS =====================

def test_issue8_ci_workflow_uses_cross_platform_baseline_constraints():
    ci_text = (REPO_ROOT / ".github" / "workflows" / "research-baseline.yml").read_text(encoding="utf-8")
    assert "-c requirements-baseline.txt" in ci_text
    assert "requirements-baseline.txt" in ci_text

    baseline_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements-baseline.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(baseline_lines) >= 20
    parsed = [Requirement(line) for line in baseline_lines]
    colorama_reqs = [r for r in parsed if r.name.lower() == "colorama"]
    assert len(colorama_reqs) == 1
    assert colorama_reqs[0].marker is not None
    assert "win32" in str(colorama_reqs[0].marker)


def test_phase5_retrieval_ranking_metrics_recall_mrr_ndcg():
    docs = [
        {"text": "Introductory discussion without numbers."},
        {"text": "Compared to GPT-3 175B \ufb01ne-tuned with Adam, LoRA reduces parameters by 10,000 times and GPU memory by 3 times."},
    ]
    m = compute_retrieval_ranking_metrics(docs, ["10,000", "3"], k=10)
    assert m["recall_at_k"] == 1.0
    assert m["mrr"] == 0.5  # first hit at rank 2
    assert 0.5 < m["ndcg_at_k"] < 1.0

    m_top1 = compute_retrieval_ranking_metrics([docs[1], docs[0]], ["10,000", "3"], k=10)
    assert m_top1["recall_at_k"] == 1.0
    assert m_top1["mrr"] == 1.0
    assert m_top1["ndcg_at_k"] == 1.0

    m_miss = compute_retrieval_ranking_metrics([docs[0]], ["99.9"], k=10)
    assert m_miss == {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}


# ===================== 8. LIVE GPU FIXES: TABLE HEADER UNITS, ABBREVIATIONS & 429 BACKOFF =====================

def test_verifier_table_column_header_unit_inheritance_and_row_swap_guard():
    """
    Reproduces the live GPU false-rejection on Table 2 (`23.54 gb`) and Table 4 (`68.5 ms`, `14.6 samples/s`):
      - Bare numbers inside Markdown table cells MUST inherit the explicit unit declared in their column header.
      - Wrong units (`23.54 MB`), row swaps (`hybrid_sota_base -> 23.54 GB`), and bare prose without table headers
        MUST STILL be strictly rejected!
    """
    from core.verifier import (
        check_numerical_and_date_consistency,
        check_table_cell_binding,
        deterministic_verify_claims,
    )

    table2_unit = {
        "id": "study_bilingual_vi_p3_t1",
        "text": (
            "Table 2: Dual-T4 VRAM Allocation by Deployment Profile\n"
            "| Profile | GPU0 (GB) | GPU1 (GB) | Total (GB) |\n"
            "| --- | --- | --- | --- |\n"
            "| hybrid_sota_base | 6.45 | 3.28 | 9.73 |\n"
            "| hybrid_sota_max | 11.36 | 12.18 | 23.54 |"
        ),
    }
    # Valid claims with Vietnamese comma decimals + column-header unit GB MUST pass!
    num_ok, date_ok, missing = check_numerical_and_date_consistency(
        "Cấu hình hybrid_sota_max tiêu thụ tổng cộng 23,54 GB VRAM.", table2_unit["text"]
    )
    assert num_ok is True and date_ok is True and missing == []

    verified, rejected, _ = deterministic_verify_claims(
        [
            {"claim_text": "Cấu hình hybrid_sota_max tiêu thụ tổng cộng 23,54 GB VRAM.", "evidence_ids": ["study_bilingual_vi_p3_t1"]},
            {"claim_text": "Cấu hình hybrid_sota_base tiêu thụ tổng cộng 9,73 GB VRAM.", "evidence_ids": ["study_bilingual_vi_p3_t1"]},
        ],
        [table2_unit],
    )
    assert len(verified) == 2 and len(rejected) == 0

    # Wrong unit (`MB` instead of `GB`) MUST still fail!
    bad_unit_ok, _, _ = check_numerical_and_date_consistency(
        "hybrid_sota_max consumes 23.54 MB VRAM.", table2_unit["text"]
    )
    assert bad_unit_ok is False

    # Row swap (`hybrid_sota_base` paired with `hybrid_sota_max`'s 23.54 GB) MUST still fail!
    swap_ok, swap_reason = check_table_cell_binding(
        "Cấu hình hybrid_sota_base tiêu thụ tổng cộng 23,54 GB VRAM.", [table2_unit]
    )
    assert swap_ok is False and "table_cell_mismatch" in swap_reason

    # Bare prose (NOT a Markdown table with `(GB)` column header) MUST NOT invent `gb`!
    prose_ok, _, _ = check_numerical_and_date_consistency(
        "The model uses 23.54 GB.", "The measured score was 23.54 on the benchmark."
    )
    assert prose_ok is False


def test_verifier_academic_abbreviation_rag_seq_and_multi_col_row_header():
    """
    Reproduces `q_rag_nq` (*RAG Lewis et al.*, Table 1):
      - `|  | RAG-Seq. | 44.5 | 56.8/68.0 | ... |` has merged group column `Col_1` + abbreviated row `RAG-Seq.`
        and column `NQ`.
      - Claim `RAG-Sequence achieves 44.5 on Natural Questions` MUST verify as SUPPORT,
        while swapped row `RAG-Token achieves 44.5 on Natural Questions` MUST STILL be rejected!
    """
    from core.verifier import (
        check_entity_value_binding,
        check_table_cell_binding,
        deterministic_verify_claims,
    )

    rag_t1_unit = {
        "id": "rag_lewis_2005.11401_p6_t1",
        "text": (
            "Table 1: Open-Domain QA Test Scores.\n"
            "| Col_1 | Model | NQ | TQA | WQ | CT |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Closed | T5-11B [52] | 34.5 | - /50.1 | 37.4 | - |\n"
            "|  | RAG-Token | 44.1 | 55.2/66.1 | 45.5 | 50.0 |\n"
            "|  | RAG-Seq. | 44.5 | 56.8/68.0 | 45.2 | 52.2 |"
        ),
    }
    bind_ok, missing = check_entity_value_binding(
        "RAG-Sequence achieves an exact match score of 44.5 on Natural Questions.",
        rag_t1_unit["text"],
    )
    assert bind_ok is True and missing == []

    tbl_ok, tbl_reason = check_table_cell_binding(
        "RAG-Sequence achieves an exact match score of 44.5 on Natural Questions.",
        [rag_t1_unit],
    )
    assert tbl_ok is True and tbl_reason == "matched_table_cell:rag_lewis_2005.11401_p6_t1"

    verified, rejected, _ = deterministic_verify_claims(
        [{"claim_text": "RAG-Sequence achieves an exact match score of 44.5 on Natural Questions.", "evidence_ids": ["rag_lewis_2005.11401_p6_t1"]}],
        [rag_t1_unit],
    )
    assert len(verified) == 1 and len(rejected) == 0

    # Sibling model swap (`RAG-Token` claiming `RAG-Seq.`'s 44.5) MUST STILL FAIL!
    swap_ok, swap_reason = check_table_cell_binding(
        "RAG-Token achieves an exact match score of 44.5 on Natural Questions.",
        [rag_t1_unit],
    )
    assert swap_ok is False and "table_cell_mismatch" in swap_reason


def test_gemini_429_exponential_cooldown_and_fail_fast(monkeypatch):
    """
    Verifies that repeated Gemini HTTP 429 responses escalate cooldown (`60s -> 120s`)
    and fail fast when all candidates are in cooldown (>30s remaining) instead of re-hammering API.
    """
    import httpx
    import pytest
    from utils.llm_client import UnifiedLLMClient
    from core.config import settings

    client = UnifiedLLMClient()
    calls: list[str] = []

    def fake_post(url, **kwargs):
        model_part = url.split("/models/")[1].split(":")[0]
        calls.append(model_part)
        return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate_limited"})

    monkeypatch.setattr(client.http_client, "post", fake_post)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "DEFAULT_LLM_MODEL", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "FALLBACK_LLM_MODEL", "gemini-3.5-flash-lite")

    with pytest.raises(RuntimeError):
        client._call_gemini("hi")
    first_call_count = len(calls)
    assert first_call_count == 3  # tried each candidate once
    assert client._quota_429_strikes["gemini-3.5-flash"] == 1
    assert client._quota_cooldown_until["gemini-3.5-flash"] > time.monotonic() + 45.0

    # Immediate second call MUST fail fast without issuing ANY HTTP requests!
    with pytest.raises(RuntimeError, match="All Gemini models in quota cooldown"):
        client._call_gemini("hi again")
    assert len(calls) == first_call_count


def test_strip_report_appendices_preserves_inline_citations_and_removes_gap_radar():
    from eval.extended_ablation_suite import _strip_report_appendices_for_scoring

    report = (
        "Transformer (big) achieves 28.4 BLEU on WMT 2014 EN-DE [1].\n\n"
        "### 🔬 Research Gap Radar\n"
        "- Hypothesis 1: Future speculative work could explore 128-layer models.\n\n"
        "### 📚 References\n"
        "[1] Vaswani et al., p. 8"
    )
    cleaned = _strip_report_appendices_for_scoring(report)
    assert "28.4 BLEU" in cleaned and "[1]" in cleaned
    assert "Research Gap Radar" not in cleaned
    assert "128-layer" not in cleaned
    assert "References" not in cleaned


# ===================== 9. WAVE 4 HARDENING (P0 / P1 / P2) =====================

def test_p0_scout_rejected_terminal_decision_never_bypasses_gatekeeper_via_trace():
    """
    Reproduces the Scout fallback Gatekeeper bypass:
    Even when `state["reasoning_trace"][-1]["action"]` is a terminal Scout action
    (`discovery_rejected`, `discovery_clarify`, `waiting_for_document`), a REJECTED
    `escalate_or_finalize` decision MUST NOT bypass Gatekeeper via `_next_default_role()`
    and terminate to `END`.
    """
    # Case A: Forged sender + reasoning_trace ending with discovery_rejected -> MUST NOT terminate
    forged_with_trace = {
        "query": "What is the BLEU score?",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_a",
            "status": "blocked",
            "decision": {
                "source_agent": "writer",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "spoofed_discovery_rejected",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_a = supervisor_hub_step(forged_with_trace)
    audits_a = [e for e in res_a["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_a) == 1 and audits_a[0]["approved"] is False
    assert str(audits_a[0]["rejection_reason"]).startswith("source_agent_mismatch")
    assert len(res_a["pending_tasks"]) == 1
    assert res_a["pending_tasks"][0]["role"] == "retrieval"
    dispatches_a = [e for e in res_a["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_a[-1]["next_role"] == "retrieval"

    # Case B: Stale round_index + discovery_clarify trace -> MUST NOT terminate
    stale_with_trace = {
        "query": "Clarify query",
        "retry_count": 1,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_b",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "stale_clarify",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_clarify"}],
    }
    res_b = supervisor_hub_step(stale_with_trace)
    audits_b = [e for e in res_b["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_b) == 1 and audits_b[0]["approved"] is False
    assert audits_b[0]["rejection_reason"] == "round_index_mismatch:0!=1"
    assert len(res_b["pending_tasks"]) == 1
    assert res_b["pending_tasks"][0]["role"] == "retrieval"

    # Case C: Invalid status + waiting_for_document trace -> MUST NOT terminate
    bad_status_with_trace = {
        "query": "Waiting doc",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_c",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "bogus_status",
                "round_index": 0,
                "reason": "corrupted_wait",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "waiting_for_document"}],
    }
    res_c = supervisor_hub_step(bad_status_with_trace)
    assert len(res_c["pending_tasks"]) == 1
    assert res_c["pending_tasks"][0]["role"] == "retrieval"

    # Case D: Legitimate Scout terminal decision + discovery_rejected trace STILL terminates cleanly
    valid_with_trace = {
        "query": "Off-topic prompt",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_d",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "discovery_rejected",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_d = supervisor_hub_step(valid_with_trace)
    assert res_d["pending_tasks"] == []
    dispatches_d = [e for e in res_d["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_d[-1]["next_role"] == END
    assert dispatches_d[-1]["policy_source"] == "agent_terminal"

    # Case E: Legacy caller without explicit decision still honors trace-based Scout termination
    legacy_no_decision = {
        "query": "Off-topic prompt",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_p0_e", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_e = supervisor_hub_step(legacy_no_decision)
    assert res_e["pending_tasks"] == []
    dispatches_e = [e for e in res_e["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_e[-1]["next_role"] == END


def test_p1_parallel_dispatch_enforces_dependencies_priority_and_deadlines(monkeypatch):
    """
    Verifies `_parallel_dispatch_node()` enforces the full `AgentTask` execution contract:
      1. `priority`: higher-priority tasks enter `TaskScheduler` ready queue first.
      2. `dependencies`: intra-batch dependencies execute strictly in topological order and
         auto-SKIP downstream dependents (`blocked_by`) when an upstream task fails.
      3. `deadline_seconds`: per-task deadlines are enforced by `TaskPolicy(timeout_seconds=...)`
         rather than ignored in favor of a hardcoded 75.0s constant.
    """
    graph_mod = importlib.import_module("core.graph")

    # ---- Sub-check 1: Priority ordering (with max_concurrency=1) ----
    start_order: list[str] = []

    def priority_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        start_order.append(q)
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Hit for {q} 42."}]}

    def _build_parallel_app(retrieval_fn):
        runners = {
            "retrieval": retrieval_fn,
            "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
            "summarizer": lambda s: {"answer": "Hit 42 [1].", "claims": [{"id": "cl1", "text": "Hit 42.", "evidence_ids": ["c_high"]}]},
            "fact_checker": lambda s: {
                "fact_check_label": "support",
                "verified_claims": [{"id": "cl1", "claim_text": "Hit 42.", "status": "SUPPORT", "evidence_ids": ["c_high"]}],
                "rejected_claims": [],
            },
            "writer": lambda s: {"final_report": "Hit 42 [1]."},
        }
        monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
        monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
        monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)
        return build_research_rag_graph(
            "cpu_min",
            auto_scout=False,
            supervisor_mode="hub",
            parallel_retrieval=True,
            start_at_node="parallel_dispatch_node",
        )

    app_prio = _build_parallel_app(priority_retrieval)
    t_low = AgentTask(
        role="retrieval", objective="low", task_id="investigate_low", priority=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "low", "max_concurrency": 1},
    )
    t_high = AgentTask(
        role="retrieval", objective="high", task_id="investigate_high", priority=10,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "high", "max_concurrency": 1},
    )
    t_mid = AgentTask(
        role="retrieval", objective="mid", task_id="investigate_mid", priority=5,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "mid", "max_concurrency": 1},
    )
    app_prio.invoke({
        "query": "priority test",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "pending_tasks": [t_low.to_dict(), t_high.to_dict(), t_mid.to_dict()],
    })
    assert start_order == ["high", "mid", "low"]

    # ---- Sub-check 2: Intra-batch dependencies + failure -> SKIPPED downstream ----
    dep_events: list[str] = []
    should_fail_parent = {"value": False}

    def dep_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        dep_events.append(f"start:{q}")
        if q == "parent" and should_fail_parent["value"]:
            raise RuntimeError("parent_failed")
        time.sleep(0.03)
        dep_events.append(f"end:{q}")
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Evidence {q} 99."}]}

    app_dep = _build_parallel_app(dep_retrieval)
    # Put dependent child FIRST in input list with HIGHER priority to prove dependencies still gate execution!
    t_child = AgentTask(
        role="retrieval", objective="child", task_id="investigate_child",
        dependencies=("investigate_parent",), priority=10,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "child"},
    )
    t_parent = AgentTask(
        role="retrieval", objective="parent", task_id="investigate_parent", priority=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "parent"},
    )
    out_dep_ok = app_dep.invoke({
        "query": "dep ok",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "pending_tasks": [t_child.to_dict(), t_parent.to_dict()],
    })
    assert dep_events == ["start:parent", "end:parent", "start:child", "end:child"]
    dag_ok = [e for e in out_dep_ok["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    assert {t["id"]: t["status"] for t in dag_ok["tasks"]} == {
        "investigate_parent": "COMPLETED",
        "investigate_child": "COMPLETED",
    }

    dep_events.clear()
    should_fail_parent["value"] = True
    out_dep_fail = app_dep.invoke({
        "query": "dep fail",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "pending_tasks": [t_child.to_dict(), t_parent.to_dict()],
    })
    assert dep_events == ["start:parent"]  # child NEVER ran!
    dag_fail = [e for e in out_dep_fail["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_fail = {t["id"]: t for t in dag_fail["tasks"]}
    assert tasks_fail["investigate_parent"]["status"] == "FAILED"
    assert tasks_fail["investigate_child"]["status"] == "SKIPPED"
    assert tasks_fail["investigate_child"]["blocked_by"] == ["investigate_parent"]
    batch_fail = [e for e in out_dep_fail["reasoning_trace"] if e.get("action") == "supervisor_parallel_batch_completed"][-1]
    assert batch_fail["failed_tasks"] == 1
    assert batch_fail["skipped_tasks"] == 1
    skip_msgs = [m for m in out_dep_fail["agent_messages"] if m.get("kind") == "parallel_task_skipped"]
    assert len(skip_msgs) == 1 and skip_msgs[0]["message_type"] == "task_skipped"

    # ---- Sub-check 3: Per-task deadline_seconds enforced ----
    slow_exited = threading.Event()

    def deadline_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        if q == "slow_deadline":
            ev = get_current_cancel_event()
            assert ev is not None
            ev.wait(timeout=3.0)
            slow_exited.set()
            return {"retrieved_docs": []}
        return {"retrieved_docs": [{"id": "c_fast", "doc_id": "d1", "page_no": 1, "text": "Fast result 88."}]}

    app_dl = _build_parallel_app(deadline_retrieval)
    t_fast = AgentTask(
        role="retrieval", objective="fast", task_id="investigate_fast", deadline_seconds=5.0,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "fast_deadline"},
    )
    t_slow = AgentTask(
        role="retrieval", objective="slow", task_id="investigate_slow", deadline_seconds=0.12,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "slow_deadline"},
    )
    t0 = time.perf_counter()
    out_dl = app_dl.invoke({
        "query": "deadline test",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "pending_tasks": [t_fast.to_dict(), t_slow.to_dict()],
    })
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Expected per-task 0.12s deadline to abort fast, took {elapsed:.2f}s"
    assert slow_exited.wait(timeout=1.0)
    dag_dl = [e for e in out_dl["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_dl = {t["id"]: t for t in dag_dl["tasks"]}
    assert tasks_dl["investigate_fast"]["status"] == "COMPLETED"
    assert tasks_dl["investigate_slow"]["status"] == "FAILED"
    assert tasks_dl["investigate_slow"]["error"] == "TaskTimeoutError"


def test_p1_parallel_dispatch_emits_dedicated_aggregate_batch_envelope_and_lineage(monkeypatch):
    """
    Verifies `_parallel_dispatch_node()` emits an independent aggregate batch result
    (`task_id == batch_id`, `batch_id` distinct from all `child_task_ids`) instead of
    borrowing `tasks[0]` (`investigate_1`), and that the next Supervisor-dispatched `reader`
    task links `parent_task_id == batch_id`.
    """
    graph_mod = importlib.import_module("core.graph")
    captured_reader_tasks: list[dict[str, Any]] = []

    def fake_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        return {"retrieved_docs": [{"id": f"c_{q[:8]}", "doc_id": "d1", "page_no": 1, "text": f"Metric {q} = 91.5%."}]}

    def capturing_reader(state: dict[str, Any]) -> dict[str, Any]:
        for t in state.get("pending_tasks") or []:
            if isinstance(t, dict) and t.get("role") == "reader":
                captured_reader_tasks.append(dict(t))
        return {"source_units": list(state.get("retrieved_docs") or [])}

    runners = {
        "retrieval": fake_retrieval,
        "reader": capturing_reader,
        "summarizer": lambda s: {"answer": "91.5% [1].", "claims": [{"id": "cl1", "text": "91.5%", "evidence_ids": ["c_Alpha ac"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "91.5%", "status": "SUPPORT", "evidence_ids": ["c_Alpha ac"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "91.5% [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)
    monkeypatch.setattr(
        graph_mod.supervisor_planner,
        "plan_query",
        lambda query, evidence_gaps=None, retry_count=0: type(
            "FakePlan",
            (),
            {
                "intent": "COMPARISON",
                "complexity": "HIGH",
                "required_entities": ["Alpha", "Beta"],
                "is_numeric_query": True,
                "is_comparative_query": True,
                "sub_queries": ["Alpha accuracy", "Beta latency"],
                "perspectives": ["general"],
                "retrieval_strategy": "hybrid",
                "alpha": 0.5,
                "top_k": 6,
            },
        )(),
    )

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
    )
    out = app.invoke({
        "query": "Compare Alpha accuracy and Beta latency",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 1,
    })

    hub_parallel_dispatch = [
        e for e in out["reasoning_trace"]
        if e.get("action") == "supervisor_hub_dispatched" and e.get("next_node") == "parallel_dispatch_node"
    ]
    batch_done = [e for e in out["reasoning_trace"] if e.get("action") == "supervisor_parallel_batch_completed"]
    dag_exec = [e for e in out["reasoning_trace"] if e.get("action") == "research_dag_executed"]

    assert len(hub_parallel_dispatch) == 1
    assert len(batch_done) == 1
    assert len(dag_exec) == 1

    batch_id = hub_parallel_dispatch[0]["batch_id"]
    assert isinstance(batch_id, str) and batch_id.startswith("batch_sub_query_r0_")
    assert batch_id not in {"investigate_1", "investigate_2"}
    assert batch_done[0]["batch_id"] == batch_id
    assert batch_done[0]["child_task_ids"] == ["investigate_1", "investigate_2"]
    assert dag_exec[0]["batch_id"] == batch_id
    assert dag_exec[0]["child_task_ids"] == ["investigate_1", "investigate_2"]

    # Result reported by retrieval batch must carry `task_id == batch_id` (NEVER `investigate_1`)
    ret_reported = [
        m for m in out["agent_messages"]
        if m.get("sender") == "retrieval" and m.get("kind") == "result_reported"
    ]
    assert len(ret_reported) == 1
    assert ret_reported[0]["task_id"] == batch_id
    assert ret_reported[0]["summary"]["batch_id"] == batch_id
    assert ret_reported[0]["summary"]["child_task_count"] == 2

    # Next dispatched `reader` task inherits `parent_task_id == batch_id` and `dependencies == [batch_id]`
    assert len(captured_reader_tasks) >= 1
    assert captured_reader_tasks[0]["parent_task_id"] == batch_id
    assert captured_reader_tasks[0].get("dependencies") == [batch_id]

    # Verify AgentResult round-trip serialization preserves `batch_id` & `child_task_ids`
    res_obj = AgentResult(
        role="retrieval",
        status="completed",
        decision={"source_agent": "retrieval", "action": "proceed", "status": "completed"},
        task_id=batch_id,
        batch_id=batch_id,
        child_task_ids=("investigate_1", "investigate_2"),
    )
    restored = AgentResult.from_dict(res_obj.to_dict())
    assert restored.task_id == batch_id
    assert restored.batch_id == batch_id
    assert restored.child_task_ids == ("investigate_1", "investigate_2")


def test_p2_real_retrieval_workers_abort_promptly_on_cooperative_cancellation(monkeypatch):
    """
    Tests cooperative cancellation on REAL retrieval workers (not dummy stubs):
      1. `HybridRetrievalAgent` running real `enhance_with_dense_and_rerank`: when Dense
         crosses the scheduler timeout, cooperative cancellation raises `TaskCancelledError`
         and guarantees `rerank_passages` is NEVER invoked afterwards.
      2. `CPUMinRetrievalAgent` running its real multi-query FTS5/BM25 loop: when query #1
         crosses the scheduler timeout, cooperative cancellation aborts before subsequent
         sub-queries or BM25/coverage-expansion steps run.
    """
    from agents.agent1_retrieval.tools import semantic_pipeline
    from core.config import settings
    from core.task_scheduler import TaskCancelledError
    from modes.cpu_min.retrieval import CPUMinRetrievalAgent
    from modes.hybrid import retrieval as hybrid_mod
    from modes.hybrid.retrieval import HybridRetrievalAgent

    corpus = [
        {"id": f"doc_c{i}", "doc_id": "d1", "page_no": i, "context_hash": f"h{i}",
         "text": f"Passage {i}: Transformer achieves 28.{i} BLEU on WMT14 EN-DE."}
        for i in range(1, 7)
    ]

    # ---- Real Worker A: HybridRetrievalAgent (Dense -> cancelled before Rerank) ----
    hybrid_agent = HybridRetrievalAgent(enable_dense=True, enable_rerank=True, rerank_keep_prefix=1)
    hybrid_agent.corpus_docs = list(corpus)
    hybrid_agent.fts5_searcher.fit(corpus)
    hybrid_agent.bm25_fallback.fit(corpus)

    monkeypatch.setattr(
        hybrid_mod,
        "probe_all_capabilities",
        lambda: {"gpu_finetune": {"online": True}, "gemini": {"online": False}},
    )
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "http://fake-kaggle-worker")

    rerank_calls = {"count": 0}
    hybrid_done = threading.Event()
    hybrid_obs = {"exc": None, "elapsed": 99.0}

    def slow_dense_rank(query, passages, **kwargs):
        ev = get_current_cancel_event()
        assert ev is not None
        ev.wait(timeout=2.5)
        return list(passages[:4]), "0" * 40

    def tracked_rerank(*args, **kwargs):
        rerank_calls["count"] += 1
        return list(args[1]), "0" * 40, False

    monkeypatch.setattr(hybrid_agent.dense, "rank", slow_dense_rank)
    monkeypatch.setattr(semantic_pipeline, "rerank_passages", tracked_rerank)

    def _run_real_hybrid():
        t0 = time.perf_counter()
        try:
            return hybrid_agent.run({
                "query": "What is the Transformer BLEU score?",
                "sub_queries": ["Transformer BLEU score"],
                "top_k": 5,
                "retry_count": 0,
            })
        except BaseException as exc:
            hybrid_obs["exc"] = type(exc).__name__
            raise
        finally:
            hybrid_obs["elapsed"] = time.perf_counter() - t0
            hybrid_done.set()

    async def _sched_hybrid():
        sched = TaskScheduler(
            [ResearchTask("real_hybrid")],
            max_concurrency=1,
            task_policies={"real_hybrid": TaskPolicy(timeout_seconds=0.14, max_retries=0)},
        )
        return await sched.run(lambda task, deps: run_in_thread_cancellable(_run_real_hybrid))

    hybrid_outcomes = asyncio.run(asyncio.wait_for(_sched_hybrid(), timeout=4.0))
    assert hybrid_outcomes["real_hybrid"].status == TaskStatus.FAILED
    assert isinstance(hybrid_outcomes["real_hybrid"].error, TaskTimeoutError)
    assert hybrid_done.wait(timeout=1.5), "Real HybridRetrievalAgent worker did not exit promptly!"
    assert hybrid_obs["exc"] == TaskCancelledError.__name__
    assert hybrid_obs["elapsed"] < 1.0
    assert rerank_calls["count"] == 0, "Reranker must NEVER run after cooperative cancellation!"

    # ---- Real Worker B: CPUMinRetrievalAgent (multi-query FTS5/BM25 aborts after query #1) ----
    cpu_agent = CPUMinRetrievalAgent()
    cpu_agent.corpus_docs = list(corpus)
    cpu_agent.fts5_searcher.fit(corpus)
    cpu_agent.bm25_fallback.fit(corpus)

    orig_fts_search = cpu_agent.fts5_searcher.search
    orig_bm25_search = cpu_agent.bm25_fallback.search
    fts_calls = {"count": 0}
    bm25_calls = {"count": 0}
    cpu_done = threading.Event()
    cpu_obs = {"exc": None, "elapsed": 99.0}

    def slow_fts_search(q, top_k=6):
        fts_calls["count"] += 1
        if fts_calls["count"] == 1:
            ev = get_current_cancel_event()
            assert ev is not None
            ev.wait(timeout=2.5)
        return orig_fts_search(q, top_k=top_k)

    def counted_bm25_search(q, top_k=6):
        bm25_calls["count"] += 1
        return orig_bm25_search(q, top_k=top_k)

    monkeypatch.setattr(cpu_agent.fts5_searcher, "search", slow_fts_search)
    monkeypatch.setattr(cpu_agent.bm25_fallback, "search", counted_bm25_search)

    def _run_real_cpu():
        t0 = time.perf_counter()
        try:
            return cpu_agent.run({
                "query": "Transformer BLEU WMT14",
                "sub_queries": ["Transformer BLEU", "WMT14 EN-DE", "attention heads", "encoder layers"],
                "top_k": 5,
                "retry_count": 0,
            })
        except BaseException as exc:
            cpu_obs["exc"] = type(exc).__name__
            raise
        finally:
            cpu_obs["elapsed"] = time.perf_counter() - t0
            cpu_done.set()

    async def _sched_cpu():
        sched = TaskScheduler(
            [ResearchTask("real_cpu_min")],
            max_concurrency=1,
            task_policies={"real_cpu_min": TaskPolicy(timeout_seconds=0.14, max_retries=0)},
        )
        return await sched.run(lambda task, deps: run_in_thread_cancellable(_run_real_cpu))

    cpu_outcomes = asyncio.run(asyncio.wait_for(_sched_cpu(), timeout=4.0))
    assert cpu_outcomes["real_cpu_min"].status == TaskStatus.FAILED
    assert isinstance(cpu_outcomes["real_cpu_min"].error, TaskTimeoutError)
    assert cpu_done.wait(timeout=1.5), "Real CPUMinRetrievalAgent worker did not exit promptly!"
    assert cpu_obs["exc"] == TaskCancelledError.__name__
    assert cpu_obs["elapsed"] < 1.0
    assert fts_calls["count"] == 1, f"Expected abort after query #1, saw {fts_calls['count']} FTS queries"
    assert bm25_calls["count"] == 0, f"BM25 should not run after FTS cancellation, saw {bm25_calls['count']}"


# ===================== 10. WAVE 5 HARDENING (REAL HTTP ABORT, EXT DEPS, STALE TRACE) =====================

def test_wave5_p1_real_loopback_http_requests_abort_promptly_on_task_timeout_and_schedule_cancel():
    """
    Proves REAL in-flight blocking HTTP requests over a live loopback TCP server (`127.0.0.1:0`)
    are genuinely aborted in < 1s (NOT blocked for the configured 45.0s HTTP timeout):
      A. `RemoteDenseRetriever.rank(..., timeout=45.0)` inside `TaskScheduler(timeout_seconds=0.2)`
         clamps timeout + closes scoped socket -> raises `TaskCancelledError`, leaves shared
         `httpx.Client` open, and does NOT poison `_unreachable_until`.
      B. `rerank_passages(..., timeout=45.0)` with a long per-task timeout (`30.0s`) is aborted
         immediately when the outer schedule times out early (`run_timeout_seconds=0.18`).
    """
    import socket
    import httpx
    import pytest
    from agents.agent1_retrieval.tools.remote_dense import RemoteDenseRetriever
    from agents.agent1_retrieval.tools.remote_rerank import rerank_passages
    from core.task_scheduler import ScheduleTimeoutError, TaskCancelledError

    stop_server = threading.Event()
    accepted_conns: list[socket.socket] = []

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    srv.settimeout(0.2)

    def _stall_server():
        while not stop_server.is_set():
            try:
                conn, _ = srv.accept()
                accepted_conns.append(conn)
                # Hold socket open without replying so client blocks in recv()!
            except socket.timeout:
                continue
            except OSError:
                break

    server_thread = threading.Thread(target=_stall_server, daemon=True)
    server_thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        passages = [
            {"id": "p1", "text": "Transformer achieves 28.4 BLEU on WMT14."},
            {"id": "p2", "text": "RAG-Sequence achieves 44.5 on Natural Questions."},
        ]

        # ---- Case A: Real RemoteDenseRetriever.rank (HTTP timeout 45s vs task timeout 0.2s) ----
        retriever = RemoteDenseRetriever()
        dense_done = threading.Event()
        dense_obs = {"exc": None, "elapsed": 99.0}

        with httpx.Client(timeout=45.0) as shared_client:
            def _run_real_dense():
                t0 = time.perf_counter()
                try:
                    return retriever.rank(
                        "BLEU score",
                        passages,
                        top_k=2,
                        client=shared_client,
                        url=base_url,
                        model="BAAI/bge-m3",
                        timeout=45.0,
                    )
                except BaseException as exc:
                    dense_obs["exc"] = type(exc).__name__
                    raise
                finally:
                    dense_obs["elapsed"] = time.perf_counter() - t0
                    dense_done.set()

            async def _sched_dense():
                sched = TaskScheduler(
                    [ResearchTask("real_dense_http")],
                    max_concurrency=1,
                    task_policies={"real_dense_http": TaskPolicy(timeout_seconds=0.2, max_retries=0)},
                )
                return await sched.run(lambda t, d: run_in_thread_cancellable(_run_real_dense))

            outcomes = asyncio.run(asyncio.wait_for(_sched_dense(), timeout=5.0))
            assert outcomes["real_dense_http"].status == TaskStatus.FAILED
            assert isinstance(outcomes["real_dense_http"].error, TaskTimeoutError)
            assert dense_done.wait(timeout=1.5), "Real HTTP dense worker thread stayed blocked!"
            assert dense_obs["elapsed"] < 1.2, f"Expected <1.2s abort, took {dense_obs['elapsed']:.2f}s"
            assert dense_obs["exc"] == TaskCancelledError.__name__
            assert retriever._unreachable_until == {}, "Cancelled request must NOT poison circuit breaker!"
            assert not shared_client.is_closed, "Shared httpx.Client must remain open for sibling branches!"

            # ---- Case B: Real rerank_passages aborted early by ScheduleTimeoutError (0.18s vs 30s task) ----
            rerank_done = threading.Event()
            rerank_obs = {"exc": None, "elapsed": 99.0}

            def _run_real_rerank():
                t0 = time.perf_counter()
                try:
                    return rerank_passages(
                        "BLEU score",
                        passages,
                        client=shared_client,
                        url=base_url,
                        model="BAAI/bge-reranker-v2-m3",
                        timeout=45.0,
                    )
                except BaseException as exc:
                    rerank_obs["exc"] = type(exc).__name__
                    raise
                finally:
                    rerank_obs["elapsed"] = time.perf_counter() - t0
                    rerank_done.set()

            async def _sched_rerank_early_cancel():
                sched = TaskScheduler(
                    [ResearchTask("real_rerank_http")],
                    max_concurrency=1,
                    task_policies={"real_rerank_http": TaskPolicy(timeout_seconds=30.0, max_retries=0)},
                    run_timeout_seconds=0.18,
                )
                return await sched.run(lambda t, d: run_in_thread_cancellable(_run_real_rerank))

            with pytest.raises(ScheduleTimeoutError):
                asyncio.run(asyncio.wait_for(_sched_rerank_early_cancel(), timeout=5.0))
            assert rerank_done.wait(timeout=1.5), "Real HTTP rerank worker stayed blocked after schedule timeout!"
            assert rerank_obs["elapsed"] < 1.2, f"Expected <1.2s early abort, took {rerank_obs['elapsed']:.2f}s"
            assert rerank_obs["exc"] == TaskCancelledError.__name__
            assert not shared_client.is_closed
    finally:
        stop_server.set()
        for c in accepted_conns:
            try:
                c.close()
            except OSError:
                pass
        try:
            srv.close()
        except OSError:
            pass
        server_thread.join(timeout=1.0)


def test_wave5_p1_scheduler_refuses_overlapping_retry_when_previous_worker_still_active():
    """
    Verifies TaskScheduler NEVER starts an overlapping retry attempt while a worker thread
    from the previous attempt is still executing, while still allowing retries when the
    previous attempt exits cleanly on cooperative cancel.
    """
    # Case A: Stuck un-cancellable worker -> overlapping retry MUST be refused!
    release_stuck = threading.Event()
    stuck_calls = {"count": 0}

    def stuck_worker():
        stuck_calls["count"] += 1
        release_stuck.wait(timeout=3.0)
        return "late"

    async def _run_stuck():
        sched = TaskScheduler(
            [ResearchTask("stuck_task")],
            max_concurrency=1,
            task_policies={"stuck_task": TaskPolicy(timeout_seconds=0.08, max_retries=1, retry_delay_seconds=0.0)},
        )
        return await sched.run(lambda t, d: run_in_thread_cancellable(stuck_worker))

    try:
        res_stuck = asyncio.run(asyncio.wait_for(_run_stuck(), timeout=5.0))["stuck_task"]
        assert res_stuck.status == TaskStatus.FAILED
        assert isinstance(res_stuck.error, TaskTimeoutError)
        assert "overlapping retry" in str(res_stuck.error).lower()
        assert res_stuck.attempts == 1
        assert stuck_calls["count"] == 1
    finally:
        release_stuck.set()

    # Case B: Cooperatively cancellable worker exits promptly -> retry attempt #2 succeeds with 0 overlap!
    active_lock = threading.Lock()
    state_tracker = {"active": 0, "peak": 0, "calls": 0}

    def cooperative_retry_worker():
        with active_lock:
            state_tracker["active"] += 1
            state_tracker["peak"] = max(state_tracker["peak"], state_tracker["active"])
            call_num = state_tracker["calls"] + 1
            state_tracker["calls"] = call_num
        try:
            if call_num == 1:
                ev = get_current_cancel_event()
                assert ev is not None
                ev.wait(timeout=3.0)
                return "cancelled_attempt_1"
            return "recovered_on_attempt_2"
        finally:
            with active_lock:
                state_tracker["active"] -= 1

    async def _run_coop():
        sched = TaskScheduler(
            [ResearchTask("coop_task")],
            max_concurrency=1,
            task_policies={"coop_task": TaskPolicy(timeout_seconds=0.08, max_retries=1, retry_delay_seconds=0.0)},
        )
        return await sched.run(lambda t, d: run_in_thread_cancellable(cooperative_retry_worker))

    res_coop = asyncio.run(asyncio.wait_for(_run_coop(), timeout=5.0))["coop_task"]
    assert res_coop.status == TaskStatus.COMPLETED
    assert res_coop.output == "recovered_on_attempt_2"
    assert res_coop.attempts == 2
    assert state_tracker["calls"] == 2
    assert state_tracker["peak"] == 1


def test_wave5_p2_parallel_dispatch_enforces_out_of_batch_and_self_dependencies(monkeypatch):
    """
    Verifies `_parallel_dispatch_node()` enforces the run-wide `AgentTask.dependencies` contract:
      1. Unsatisfied out-of-batch dependency (`verification_1`) -> task is SKIPPED with
         `blocked_by=["verification_1"]` and cascades SKIPPED to downstream batch dependents.
      2. Satisfied out-of-batch dependency (`scout_done`) recorded in Blackboard -> task executes.
      3. Self-dependency (`t_self` depends on `t_self`) -> explicitly marked FAILED
         (`InvalidTaskDependencyError`), never silently stripped; healthy siblings still complete.
    """
    graph_mod = importlib.import_module("core.graph")
    executed_queries: list[str] = []

    def tracking_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        executed_queries.append(q)
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Hit {q} 55."}]}

    runners = {
        "retrieval": tracking_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {"answer": "Hit 55 [1].", "claims": [{"id": "cl1", "text": "Hit 55.", "evidence_ids": ["c_healthy"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "Hit 55.", "status": "SUPPORT", "evidence_ids": ["c_healthy"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "Hit 55 [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
        start_at_node="parallel_dispatch_node",
    )

    # ---- Case 1 & 2: Unmet external dep vs satisfied external dep ----
    t_unmet = AgentTask(
        role="retrieval", objective="blocked by unmet ext", task_id="investigate_unmet",
        dependencies=("verification_1",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "unmet"},
    )
    t_cascade = AgentTask(
        role="retrieval", objective="blocked by cascade", task_id="investigate_cascade",
        dependencies=("investigate_unmet",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "cascade"},
    )
    t_satisfied = AgentTask(
        role="retrieval", objective="allowed by satisfied ext", task_id="investigate_satisfied",
        dependencies=("scout_task_done",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "healthy"},
    )
    out_ext = app.invoke({
        "query": "external dep check",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "agent_messages": [
            make_agent_message(
                sender="scout",
                recipient="supervisor",
                kind="result_reported",
                action="proceed",
                reason="pdf_ready",
                task_id="scout_task_done",
                round_index=0,
            )
        ],
        "pending_tasks": [t_unmet.to_dict(), t_cascade.to_dict(), t_satisfied.to_dict()],
    })
    assert executed_queries == ["healthy"]
    dag_ext = [e for e in out_ext["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_ext = {t["id"]: t for t in dag_ext["tasks"]}
    assert set(tasks_ext) == {"investigate_unmet", "investigate_cascade", "investigate_satisfied"}
    assert "verification_1" not in tasks_ext and "scout_task_done" not in tasks_ext
    assert tasks_ext["investigate_satisfied"]["status"] == "COMPLETED"
    assert tasks_ext["investigate_unmet"]["status"] == "SKIPPED"
    assert tasks_ext["investigate_unmet"]["blocked_by"] == ["verification_1"]
    assert tasks_ext["investigate_cascade"]["status"] == "SKIPPED"
    assert tasks_ext["investigate_cascade"]["blocked_by"] == ["investigate_unmet"]

    # ---- Case 3: Self-dependency rejected explicitly while healthy sibling completes ----
    executed_queries.clear()
    t_self = AgentTask(
        role="retrieval", objective="self dep", task_id="investigate_self",
        dependencies=("investigate_self",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "self"},
    )
    t_after_self = AgentTask(
        role="retrieval", objective="after self", task_id="investigate_after_self",
        dependencies=("investigate_self",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "after_self"},
    )
    t_ok = AgentTask(
        role="retrieval", objective="ok sibling", task_id="investigate_ok",
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "healthy"},
    )
    out_self = app.invoke({
        "query": "self dep check",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "pending_tasks": [t_self.to_dict(), t_after_self.to_dict(), t_ok.to_dict()],
    })
    assert executed_queries == ["healthy"]
    dag_self = [e for e in out_self["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_self = {t["id"]: t for t in dag_self["tasks"]}
    assert tasks_self["investigate_self"]["status"] == "FAILED"
    assert tasks_self["investigate_self"]["error"] == "InvalidTaskDependencyError"
    assert tasks_self["investigate_self"]["attempts"] == 0
    assert tasks_self["investigate_after_self"]["status"] == "SKIPPED"
    assert tasks_self["investigate_after_self"]["blocked_by"] == ["investigate_self"]
    assert tasks_self["investigate_ok"]["status"] == "COMPLETED"


def test_wave5_p2_legacy_scout_fallback_rejects_stale_or_mismatched_traces():
    """
    Verifies the legacy no-decision Scout fallback rejects stale traces from a different
    `task_id`, `round_index`, `run_id`, `correlation_id`, or completed Scout turn, while
    still terminating when a fresh matching legacy trace is present.
    """
    # 1. Mismatched task_id -> MUST NOT terminate
    stale_task = {
        "query": "q",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_new", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected", "task_id": "task_scout_old"}],
    }
    res_1 = supervisor_hub_step(stale_task)
    assert len(res_1["pending_tasks"]) == 1 and res_1["pending_tasks"][0]["role"] == "retrieval"

    # 2. Mismatched round_index (trace round 0 on retry round 1) -> MUST NOT terminate
    stale_round = {
        "query": "q",
        "retry_count": 1,
        "last_result": {"role": "scout", "task_id": "task_scout_r1", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected", "round_index": 0}],
    }
    res_2 = supervisor_hub_step(stale_round)
    assert len(res_2["pending_tasks"]) == 1 and res_2["pending_tasks"][0]["role"] == "retrieval"

    # 3. Unscoped legacy trace leaked into retry round (>0) -> MUST NOT terminate
    unscoped_retry = {
        "query": "q",
        "retry_count": 1,
        "last_result": {"role": "scout", "task_id": "task_scout_r1", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_3 = supervisor_hub_step(unscoped_retry)
    assert len(res_3["pending_tasks"]) == 1 and res_3["pending_tasks"][0]["role"] == "retrieval"

    # 4. Mismatched run_id -> MUST NOT terminate
    stale_run = {
        "query": "q",
        "run_id": "run_new_2",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_2", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected", "run_id": "run_old_1"}],
    }
    res_4 = supervisor_hub_step(stale_run)
    assert len(res_4["pending_tasks"]) == 1 and res_4["pending_tasks"][0]["role"] == "retrieval"

    # 5. Completed Scout status with leftover discovery_rejected trace -> MUST NOT terminate
    completed_scout = {
        "query": "q",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_ok", "status": "completed"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_5 = supervisor_hub_step(completed_scout)
    assert len(res_5["pending_tasks"]) == 1 and res_5["pending_tasks"][0]["role"] == "retrieval"

    # 6. Fresh matching legacy trace on round 1 -> STILL terminates cleanly
    fresh_r1 = {
        "query": "q",
        "run_id": "run_active",
        "retry_count": 1,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_r1",
            "correlation_id": "corr_r1",
            "status": "blocked",
        },
        "reasoning_trace": [{
            "agent": "ScoutAgent",
            "action": "discovery_rejected",
            "task_id": "task_scout_r1",
            "correlation_id": "corr_r1",
            "run_id": "run_active",
            "round_index": 1,
        }],
    }
    res_6 = supervisor_hub_step(fresh_r1)
    assert res_6["pending_tasks"] == []
    dispatches_6 = [e for e in res_6["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_6[-1]["next_role"] == END



