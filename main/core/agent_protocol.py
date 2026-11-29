"""
Typed Multi-Agent Communication Protocol (`AgentTask`, `AgentResult`, `AgentMessage`).

Provides structured, checkpoint-safe contracts between the Supervisor Hub and all 6 specialist
agents (`scout`, `retrieval`, `reader`, `summarizer`, `fact_checker`, `writer`) plus
`comparison_review`. Keeps blackboard messages compact (metadata & short focus strings only,
never raw chunk or PDF blobs) so SQLite checkpoints stay small and fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import time
from typing import Any, Iterable, Mapping

from core.coordination import AgentDecision


MAX_FOCUS_ITEMS = 4
MAX_FOCUS_LEN = 220
MAX_SOURCE_IDS = 12

# Canonical mapping from protocol `AgentResult.status` / DAG status strings to `TaskStatus` values.
# `blocked` (e.g. Scout rejection/clarification/download_failed) is an explicit terminal non-success
# outcome mapped to `SKIPPED`: it blocks `depends_on_success` while satisfying `depends_on_terminal`,
# distinguishing a finished blocked turn from an unknown/pending dependency.
TERMINAL_RESULT_STATUS_MAP: dict[str, str] = {
    "completed": "COMPLETED",
    "failed": "FAILED",
    "error": "FAILED",
    "skipped": "SKIPPED",
    "blocked": "SKIPPED",
    "cancelled": "CANCELLED",
}


def resolve_terminal_task_status(raw_status: Any) -> str | None:
    """Resolve a protocol result or task status string into a canonical terminal TaskStatus name, or None."""
    key = str(raw_status or "").strip().lower()
    if not key:
        return None
    return TERMINAL_RESULT_STATUS_MAP.get(key)


def _clean_focus(items: Iterable[Any] | None) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in items or ():
        if isinstance(item, str):
            text = " ".join(item.split())[:MAX_FOCUS_LEN]
            if text and text not in cleaned:
                cleaned.append(text)
        if len(cleaned) >= MAX_FOCUS_ITEMS:
            break
    return tuple(cleaned)


def _clean_ids(items: Iterable[Any] | None) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in items or ():
        val = str(item).strip()
        if val and val not in cleaned:
            cleaned.append(val)
        if len(cleaned) >= MAX_SOURCE_IDS:
            break
    return tuple(cleaned)


def _compact_metadata(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only JSON-safe scalar/short-list metadata in protocol payloads."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k)
        if v is None or isinstance(v, (bool, int, float)):
            out[key] = v
        elif isinstance(v, str):
            out[key] = v[:240]
        elif isinstance(v, (list, tuple)):
            compact_list: list[Any] = []
            for elem in list(v)[:8]:
                if elem is None or isinstance(elem, (bool, int, float)):
                    compact_list.append(elem)
                elif isinstance(elem, str):
                    compact_list.append(elem[:160])
            out[key] = compact_list
    return out


@dataclass(frozen=True)
class AgentTask:
    """Typed work order dispatched by the Supervisor Hub to a specialist agent."""

    role: str
    objective: str
    sender: str = "supervisor"
    reason: str = "scheduled"
    focus: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    budget_category: str | None = None
    round_index: int = 0
    task_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_task_id: str | None = None
    correlation_id: str | None = None
    run_id: str | None = None
    dependencies: tuple[str, ...] = ()
    priority: int = 0
    deadline_seconds: float | None = None
    status: str = "pending"

    def __post_init__(self):
        object.__setattr__(self, "role", str(self.role or "").strip())
        object.__setattr__(self, "objective", " ".join(str(self.objective or "").split())[:260])
        object.__setattr__(self, "sender", str(self.sender or "supervisor").strip())
        object.__setattr__(self, "reason", str(self.reason or "scheduled").strip())
        object.__setattr__(self, "focus", _clean_focus(self.focus))
        object.__setattr__(self, "source_ids", _clean_ids(self.source_ids))
        object.__setattr__(self, "round_index", max(0, int(self.round_index or 0)))
        object.__setattr__(self, "metadata", _compact_metadata(self.metadata))
        parent_tid = str(self.parent_task_id or "").strip() or None
        run_id_val = str(self.run_id or "").strip() or None
        object.__setattr__(self, "parent_task_id", parent_tid)
        object.__setattr__(self, "run_id", run_id_val)
        object.__setattr__(self, "dependencies", _clean_ids(self.dependencies))
        try:
            object.__setattr__(self, "priority", int(self.priority or 0))
        except (TypeError, ValueError):
            object.__setattr__(self, "priority", 0)
        if self.deadline_seconds is not None:
            try:
                dl = float(self.deadline_seconds)
                object.__setattr__(self, "deadline_seconds", dl if dl > 0 else None)
            except (TypeError, ValueError):
                object.__setattr__(self, "deadline_seconds", None)
        object.__setattr__(self, "status", str(self.status or "pending").strip().lower() or "pending")
        if not self.task_id:
            basis = json.dumps(
                [
                    self.sender,
                    self.role,
                    self.reason,
                    self.round_index,
                    list(self.focus),
                    list(self.source_ids),
                    self.metadata.get("branch_index"),
                    self.metadata.get("target_pdf"),
                    self.metadata.get("target_query"),
                    parent_tid,
                ],
                ensure_ascii=False,
            )
            tid = f"task_{self.role}_{sha256(basis.encode('utf-8')).hexdigest()[:10]}"
            object.__setattr__(self, "task_id", tid)
        corr_id = str(self.correlation_id or "").strip() or self.task_id
        object.__setattr__(self, "correlation_id", corr_id)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "role": self.role,
            "objective": self.objective,
            "sender": self.sender,
            "reason": self.reason,
            "focus": list(self.focus),
            "source_ids": list(self.source_ids),
            "budget_category": self.budget_category,
            "round_index": self.round_index,
            "metadata": dict(self.metadata),
            "parent_task_id": self.parent_task_id,
            "correlation_id": self.correlation_id,
            "status": self.status,
            "priority": self.priority,
        }
        if self.run_id:
            payload["run_id"] = self.run_id
        if self.dependencies:
            payload["dependencies"] = list(self.dependencies)
        if self.deadline_seconds is not None:
            payload["deadline_seconds"] = self.deadline_seconds
        return payload

    def to_handoff_request(self) -> dict[str, Any] | None:
        """Convert a corrective task into the legacy handoff request dict consumed by `prepare_handoff_input`."""
        if not self.budget_category and self.reason in {"scheduled", "initial_plan", "normal_progression"}:
            return None
        payload: dict[str, Any] = {
            "action": "agent_handoff",
            "sender": self.sender,
            "recipient": self.role,
            "reason": self.reason,
            "focus": list(self.focus),
            "source_ids": list(self.source_ids),
            "task_id": self.task_id,
            "retry_count": self.round_index,
        }
        if self.parent_task_id:
            payload["parent_task_id"] = self.parent_task_id
        if self.correlation_id:
            payload["correlation_id"] = self.correlation_id
        if self.metadata.get("signature"):
            payload["signature"] = self.metadata["signature"]
        if self.metadata.get("decision_id"):
            payload["decision_id"] = self.metadata["decision_id"]
        if self.metadata.get("strategy_hint"):
            payload["strategy_hint"] = self.metadata["strategy_hint"]
        if self.metadata.get("missing_entities"):
            payload["missing_entities"] = list(self.metadata["missing_entities"])
        if self.metadata.get("decision_reason"):
            payload["decision_reason"] = self.metadata["decision_reason"]
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AgentTask":
        return cls(
            task_id=str(raw.get("task_id") or ""),
            role=str(raw.get("role") or ""),
            objective=str(raw.get("objective") or ""),
            sender=str(raw.get("sender") or "supervisor"),
            reason=str(raw.get("reason") or "scheduled"),
            focus=tuple(raw.get("focus") or ()),
            source_ids=tuple(raw.get("source_ids") or ()),
            budget_category=raw.get("budget_category"),
            round_index=int(raw.get("round_index") or 0),
            metadata=dict(raw.get("metadata") or {}),
            parent_task_id=raw.get("parent_task_id"),
            correlation_id=raw.get("correlation_id"),
            run_id=raw.get("run_id"),
            dependencies=tuple(raw.get("dependencies") or ()),
            priority=int(raw.get("priority") or 0),
            deadline_seconds=raw.get("deadline_seconds"),
            status=str(raw.get("status") or "pending"),
        )


@dataclass(frozen=True)
class AgentResult:
    """Compact structured outcome returned by a specialist agent to the Supervisor Hub."""

    role: str
    status: str
    decision: dict[str, Any]
    task_id: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    tools_used: tuple[str, ...] = ()
    round_index: int = 0
    parent_task_id: str | None = None
    correlation_id: str | None = None
    run_id: str | None = None
    result_ref: str | None = None
    batch_id: str | None = None
    child_task_ids: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "role", str(self.role or "").strip())
        object.__setattr__(self, "status", str(self.status or "completed").strip())
        object.__setattr__(self, "summary", _compact_metadata(self.summary))
        object.__setattr__(self, "tools_used", tuple(str(t) for t in (self.tools_used or ())[:8] if str(t).strip()))
        object.__setattr__(self, "round_index", max(0, int(self.round_index or 0)))
        object.__setattr__(self, "parent_task_id", str(self.parent_task_id or "").strip() or None)
        corr = str(self.correlation_id or "").strip() or (str(self.task_id or "").strip() or None)
        object.__setattr__(self, "correlation_id", corr)
        object.__setattr__(self, "run_id", str(self.run_id or "").strip() or None)
        object.__setattr__(self, "result_ref", str(self.result_ref or "").strip() or None)
        object.__setattr__(self, "batch_id", str(self.batch_id or "").strip() or None)
        object.__setattr__(self, "child_task_ids", _clean_ids(self.child_task_ids))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "role": self.role,
            "status": self.status,
            "summary": dict(self.summary),
            "decision": dict(self.decision),
            "tools_used": list(self.tools_used),
            "round_index": self.round_index,
            "parent_task_id": self.parent_task_id,
            "correlation_id": self.correlation_id,
        }
        if self.run_id:
            payload["run_id"] = self.run_id
        if self.result_ref:
            payload["result_ref"] = self.result_ref
        if self.batch_id:
            payload["batch_id"] = self.batch_id
        if self.child_task_ids:
            payload["child_task_ids"] = list(self.child_task_ids)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AgentResult":
        return cls(
            task_id=raw.get("task_id"),
            role=str(raw.get("role") or ""),
            status=str(raw.get("status") or "completed"),
            summary=dict(raw.get("summary") or {}),
            decision=dict(raw.get("decision") or {}),
            tools_used=tuple(raw.get("tools_used") or ()),
            round_index=int(raw.get("round_index") or 0),
            parent_task_id=raw.get("parent_task_id"),
            correlation_id=raw.get("correlation_id"),
            run_id=raw.get("run_id"),
            result_ref=raw.get("result_ref"),
            batch_id=raw.get("batch_id"),
            child_task_ids=tuple(raw.get("child_task_ids") or ()),
        )


def _resolve_message_type(kind: str, action: str) -> str:
    k = str(kind or "").strip().lower()
    a = str(action or "").strip().lower()
    if k == "task_assigned":
        return "task_request"
    if k == "decision_approved":
        return "task_accepted"
    if k == "decision_rejected":
        return "task_rejected"
    if k in {"result_reported", "parallel_task_completed"}:
        return "task_completed"
    if k == "parallel_task_skipped":
        return "task_skipped"
    if k == "parallel_task_failed":
        return "task_failed"
    if k == "decision_proposed":
        if a in {"request_more_evidence", "request_unread_chunks", "discover_additional_literature"}:
            return "evidence_request"
        if a in {"request_verification", "revise_draft", "revise_rejected_claims"}:
            return "review_request"
        return "task_request"
    if k == "arbitration":
        return "review_response"
    return k or "task_event"


def make_agent_message(
    *,
    sender: str,
    recipient: str,
    kind: str,
    action: str,
    reason: str = "",
    task_id: str | None = None,
    parent_task_id: str | None = None,
    correlation_id: str | None = None,
    run_id: str | None = None,
    message_type: str | None = None,
    focus: Iterable[str] | None = None,
    summary: Mapping[str, Any] | None = None,
    round_index: int = 0,
) -> dict[str, Any]:
    """Create a compact, checkpoint-safe blackboard message for `state['agent_messages']`."""
    ts = round(time.time(), 3)
    cleaned_focus = list(_clean_focus(focus))
    resolved_corr = str(correlation_id or "").strip() or (str(task_id or "").strip() or None)
    resolved_parent = str(parent_task_id or "").strip() or None
    resolved_run_id = str(run_id or "").strip() or None
    resolved_type = str(message_type or "").strip() or _resolve_message_type(kind, action)
    basis = f"{sender}:{recipient}:{kind}:{action}:{task_id or ''}:{resolved_corr or ''}:{resolved_run_id or ''}:{round_index}:{ts}"
    payload: dict[str, Any] = {
        "message_id": f"msg_{sha256(basis.encode('utf-8')).hexdigest()[:10]}",
        "sender": str(sender),
        "recipient": str(recipient),
        "kind": str(kind),
        "message_type": resolved_type,
        "task_id": task_id,
        "parent_task_id": resolved_parent,
        "correlation_id": resolved_corr,
        "action": str(action),
        "reason": str(reason or "")[:200],
        "focus": cleaned_focus,
        "summary": _compact_metadata(summary),
        "round_index": max(0, int(round_index or 0)),
        "timestamp": ts,
    }
    if resolved_run_id:
        payload["run_id"] = resolved_run_id
    return payload


def compact_result_summary(
    role: str,
    state: Mapping[str, Any],
    update: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract lightweight scalar telemetry for `AgentResult.summary` without storing raw chunk/PDF blobs."""
    merged_units = update.get("source_units") if "source_units" in update else state.get("source_units")
    merged_docs = update.get("retrieved_docs") if "retrieved_docs" in update else state.get("retrieved_docs")
    summary: dict[str, Any] = {}

    if role == "scout":
        pdf_paths = update.get("pdf_paths") or state.get("pdf_paths") or []
        summary["scout_decision"] = str(update.get("scout_decision") or ("retained" if pdf_paths else "none"))
        summary["pdf_count"] = len(pdf_paths)
        if update.get("answer_status"):
            summary["answer_status"] = str(update["answer_status"])
    elif role == "retrieval":
        summary["retrieved_count"] = len(merged_docs or [])
        summary["no_new_evidence"] = bool(update.get("no_new_evidence", state.get("no_new_evidence", False)))
        if update.get("retrieval_strategy"):
            summary["retrieval_strategy"] = str(update["retrieval_strategy"])
    elif role == "reader":
        summary["source_units_count"] = len(merged_units or [])
        summary["retrieved_count"] = len(merged_docs or [])
    elif role == "summarizer":
        summary["has_answer"] = bool(str(update.get("answer") or "").strip())
        summary["claims_count"] = len(update.get("claims") or [])
        summary["critic_action"] = str(update.get("critic_action") or "approve")
        if update.get("answer_status"):
            summary["answer_status"] = str(update["answer_status"])
    elif role == "fact_checker":
        summary["fact_check_label"] = str(update.get("fact_check_label") or "not_enough_info")
        summary["verified_count"] = len(update.get("verified_claims") or [])
        summary["rejected_count"] = len(update.get("rejected_claims") or [])
        summary["gaps_count"] = len(update.get("evidence_gaps") or [])
    elif role == "writer":
        report = str(update.get("final_report") or "")
        summary["report_length"] = len(report)
        summary["confidence"] = str(update.get("confidence") or state.get("confidence") or "")
        if update.get("answer_status"):
            summary["answer_status"] = str(update["answer_status"])
    elif role == "comparison_review":
        summary["answer_status"] = str(update.get("answer_status") or "")
        summary["report_length"] = len(str(update.get("final_report") or ""))

    return summary


def normalize_decision_dict(
    role: str,
    decision: AgentDecision | Mapping[str, Any] | None,
    *,
    round_index: int = 0,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Ensure every specialist emits a valid, serialized `AgentDecision` dict (defaulting to `proceed`)."""
    if isinstance(decision, AgentDecision):
        data = decision.to_dict()
        if task_id and not data.get("task_id"):
            data["task_id"] = task_id
        return data
    if isinstance(decision, Mapping):
        coerced = AgentDecision(
            source_agent=str(decision.get("source_agent") or role),  # type: ignore[arg-type]
            action=decision.get("action") or decision.get("next_action") or "proceed",
            target_agent=decision.get("target_agent") or decision.get("recipient"),
            reason=str(decision.get("reason") or ""),
            evidence_refs=decision.get("evidence_refs") or decision.get("evidence_ids") or (),
            parameters=decision.get("parameters") if isinstance(decision.get("parameters"), Mapping) else {},
            suggested_queries=decision.get("suggested_queries"),
            focus=decision.get("focus"),
            round_index=int(decision.get("round_index") if decision.get("round_index") is not None else round_index),
            status=str(decision.get("status") or "completed"),
            decision_id=decision.get("decision_id"),
            task_id=decision.get("task_id") or task_id,
            signature=decision.get("signature"),
        )
        return coerced.to_dict()
    default_dec = AgentDecision(
        source_agent=role,  # type: ignore[arg-type]
        action="proceed",
        reason="completed",
        round_index=round_index,
        status="completed",
        task_id=task_id,
    )
    return default_dec.to_dict()
