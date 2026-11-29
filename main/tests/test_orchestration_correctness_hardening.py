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

