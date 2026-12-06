"""Shared execution and persistence for queued, synchronous and streaming research."""

import asyncio
import hashlib
import inspect
import os
import re
import time
import uuid
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from langgraph.graph import END

from api.citations import file_sha256, pin_citation_provenance
from api.figures import pin_answer_figures
from api.run_manifest import RUN_MANIFEST_ACTION, manifest_event
from core import db
from core.citation_audit import get_citation_audit
from core.comparison_plan import (
    COMPARISON_REVIEW, DEFAULT_COMPARISON_TIMEOUT_SECONDS, ComparisonBudget, comparison_schedule,
    incomplete_comparison, resolve_comparison_timeout_seconds, use_comparison_budget,
)
from core.config import RunConfig
from core.graph import build_research_rag_graph, resolve_next_node_after_checkpoint
from core.schemas import (
    VerificationStatus,
    is_pre_research_control_status,
    normalize_verification_status,
    resolve_verification_status,
)
from core.supervisor import supervisor_planner
from core.task_scheduler import ParallelPolicy, ScheduleTimeoutError, resolve_parallel_policy, should_enable_parallel_dispatch
from core.token_usage import RunTokenLedger, TOKEN_USAGE_ACTION, capture_token_usage
from core.worker_observations import (
    PROVIDER_INFERENCE_ACTION,
    WORKER_INFERENCE_ACTION,
    capture_worker_observations,
    drain_worker_observations,
)
from utils.language import localized_status_message, resolve_language_bundle
from utils.logger import logger


WAITING_MESSAGE = "Vui lòng chọn một tài liệu trong kho hoặc bật Auto-Scout để bắt đầu nghiên cứu."
WAITING_REPORT = f"# Thông báo Hệ thống\n\n> **Trạng thái:** `WAITING_FOR_DOCUMENT`\n\n{WAITING_MESSAGE}"
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}
CHECKPOINT_STATE_KEYS = (
    "run_id",
    "source_run_id",
    "query",
    "query_with_context",
    "resolved_query",
    "inherited_entities",
    "chat_history",
    "document_scope",
    "query_language",
    "answer_language",
    "source_language",
    "pdf_path",
    "pdf_paths",
    "intent",
    "complexity",
    "sub_queries",
    "required_entities",
    "is_numeric_query",
    "is_comparative_query",
    "alpha",
    "top_k",
    "retry_count",
    "max_reflection_loops",
    "handoff_budgets",
    "handoff_budget_limits",
    "dag_round_index",
    "draft_revision_needed",
    "budget_exhausted",
    "verification_incomplete",
    "research_completed",
    "publication_policy",
    "committed_task_commits",
    "task_proposals",
    "supervisor_mode",
    "workflow_plan",
    "peer_negotiation_rounds",
    "peer_negotiation_outcome",
    "enable_retrieval_strategy_switch",
    "pending_tasks",
    "last_result",
    "agent_messages",
    "retrieved_docs",
    "seen_chunks",
    "no_new_evidence",
    "source_units",
    "answer",
    "short_answer",
    "claims",
    "evidence_spans",
    "critic_action",
    "critic_feedback",
    "verified_claims",
    "rejected_claims",
    "evidence_gaps",
    "fact_check_label",
    "verification_status",
    "verification_summary",
    "verification_error",
    "generator_model_family",
    "verifier_model_family",
    "answer_status",
    "confidence",
    "final_report",
    "statistical_audit",
    "code_verification",
    "document_schema",
    "reasoning_trace",
)


def _source_path(value: str | None) -> Path | None:
    if not value:
        return None
    try:
        path = Path(value).resolve(strict=True)
        return path if path.suffix.lower() in DOCUMENT_EXTENSIONS and path.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def _document_snapshot(path: Path, document: dict[str, Any] | None = None) -> dict[str, Any] | None:
    digest = file_sha256(path)
    if digest is None:
        return None
    document = document or {}
    document_id = document.get("id")
    source_id = document_id or "local_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:24]
    return {
        "id": source_id,
        "name": document.get("name") or path.name,
        "path": str(path),
        "sha256": digest,
        "catalogued": bool(document_id),
    }


def _resolve_paths(paths: list[str]) -> list[dict[str, Any]]:
    catalog = {}
    for document in db.list_documents():
        path = _source_path(document.get("path"))
        if path is not None:
            catalog.setdefault(path, document)
    unique = dict.fromkeys(path for value in paths if (path := _source_path(value)) is not None)
    return [snapshot for path in unique if (snapshot := _document_snapshot(path, catalog.get(path))) is not None]


def _resolve_selection(ids: tuple[str, ...], path: str | None) -> list[dict[str, Any]]:
    if not ids:
        return _resolve_paths([path]) if path else []
    selected = []
    seen = set()
    for document_id in dict.fromkeys(ids):
        document = db.get_document(document_id)
        source = _source_path(document.get("path")) if document else None
        if source is not None and source not in seen:
            snapshot = _document_snapshot(source, document)
            if snapshot is not None:
                selected.append(snapshot)
                seen.add(source)
    return selected


def run_answer_status(record: dict[str, Any]) -> str | None:
    for event in reversed(record.get("reasoning_trace") or []):
        if event.get("action") == "run_outcome":
            return event.get("answer_status")
        if event.get("action") == "waiting_for_document":
            return "WAITING_FOR_DOCUMENT"
    return None


def run_verification_summary(record: dict[str, Any]) -> dict[str, Any]:
    """Extracts persisted verification_summary from a run record, falling back to deterministic synthesis."""
    if not isinstance(record, dict):
        return {}
    traces = [ev for ev in (record.get("reasoning_trace") or []) if isinstance(ev, dict)]
    for event in reversed(traces):
        if event.get("action") == "run_outcome" and isinstance(event.get("verification_summary"), dict):
            return dict(event["verification_summary"])

    ans_status = run_answer_status(record)
    if is_pre_research_control_status(ans_status):
        return {}

    v_claims = list(record.get("verified_claims") or [])
    r_claims = list(record.get("rejected_claims") or [])
    contradicted_cnt = sum(
        1 for r in r_claims
        if isinstance(r, dict) and str(r.get("status") or "").strip().lower() in {"contradict", "contradicted", "refuted"}
    )
    insufficient_cnt = len(r_claims) - contradicted_cnt
    run_status = str(record.get("status") or "").strip().lower()
    audit_failed = any(ev.get("action") == "citation_audit_failed_closed" for ev in traces)
    unresolved = any(ev.get("action") == "unresolved_review" for ev in traces)
    audit_dropped = 0
    for ev in reversed(traces):
        if ev.get("action") == "citation_audit" and isinstance(ev.get("citation_audit"), dict):
            audit_dropped = len(ev["citation_audit"].get("audit_dropped_claim_ids") or [])
            break

    _, summary = resolve_verification_status(
        supported_count=len(v_claims),
        contradicted_count=contradicted_cnt,
        insufficient_count=insufficient_cnt,
        audit_dropped_count=audit_dropped,
        answer_status=ans_status,
        processing_status="VERIFICATION_FAILED" if (audit_failed or run_status == "failed") else None,
        verification_complete=not (audit_failed or run_status == "failed"),
        is_escalation=unresolved,
        audit_failed=audit_failed,
        verification_error=record.get("error") if run_status == "failed" else None,
    )
    return summary


def run_verification_status(record: dict[str, Any]) -> str | None:
    """Returns canonical 5-state `VerificationStatus` for a persisted run record (or None for pre-research waits)."""
    if not isinstance(record, dict):
        return None
    traces = [ev for ev in (record.get("reasoning_trace") or []) if isinstance(ev, dict)]
    for event in reversed(traces):
        if event.get("action") == "run_outcome":
            if "verification_status" in event:
                raw = event.get("verification_status")
                if raw is None:
                    return None
                norm = normalize_verification_status(raw)
                return norm.value if norm else str(raw)
    ans_status = run_answer_status(record)
    if is_pre_research_control_status(ans_status):
        return None
    for event in reversed(traces):
        if event.get("action") == "citation_audit" and isinstance(event.get("citation_audit"), dict):
            raw = event["citation_audit"].get("verification_status")
            norm = normalize_verification_status(raw)
            if norm is not None:
                return norm.value
    if str(record.get("status") or "").strip().lower() in {"queued", "processing", "pending", "cancelled"}:
        return None
    summary = run_verification_summary(record)
    return summary.get("status")


@dataclass(frozen=True)
class ResearchRequest:
    query: str
    config: RunConfig
    mode: str | None = None
    document_ids: tuple[str, ...] = ()
    pdf_path: str | None = None
    auto_scout: bool = False
    max_reflection_loops: int | None = None
    chat_history: list[dict[str, str]] = field(default_factory=list)
    session_id: str | None = None
    parallel_retrieval: bool | None = None
    parallel_policy: ParallelPolicy = ParallelPolicy.AUTO
    comparison_plan: bool = False
    comparison_timeout_seconds: float = field(default_factory=resolve_comparison_timeout_seconds)
    token_budget: int | None = None
    answer_language: str | None = None
    supervisor_mode: str | None = None
    enable_retrieval_strategy_switch: bool = False
    resume_state: dict[str, Any] | None = None
    resumed_from_run_id: str | None = None
    resumed_from_step: int | None = None
    resumed_from_node: str | None = None
    resume_start_at_node: str | None = None


@dataclass(frozen=True)
class RunStep:
    node: str
    output: dict[str, Any]
    traces: list[dict[str, Any]]


@dataclass(frozen=True)
class ResearchResult:
    record: dict[str, Any]
    state: dict[str, Any]


@dataclass(frozen=True)
class ResearchRun:
    record: dict[str, Any]
    task: asyncio.Task[ResearchResult] | None
    steps: asyncio.Queue[RunStep | None] | None

    async def result(self) -> ResearchResult:
        if self.task is None:
            return ResearchResult(self.record, {})
        return await asyncio.shield(self.task)


def _node_to_live_role(node_name: str) -> str:
    low = str(node_name or "").strip().lower()
    if "supervisor" in low:
        return "supervisor"
    if "scout" in low or "planner" in low:
        return "scout"
    if "parallel" in low or "retrieval" in low:
        return "retrieval"
    if "reader" in low:
        return "reader"
    if "summarizer" in low:
        return "summarizer"
    if "fact" in low or "verify" in low:
        return "fact_checker"
    if "writer" in low or "escalation" in low or "comparison_review" in low:
        return "writer"
    return "supervisor"


def _match_source_catalog_id(raw_doc: Any, sources: list[dict[str, Any]]) -> str | None:
    cand = str(raw_doc or "").strip()
    if not cand:
        return sources[0]["id"] if len(sources) == 1 else None
    cand_low = cand.lower()
    cand_base = os.path.basename(cand).lower()
    cand_stem = os.path.splitext(cand_base)[0]
    for src in sources:
        sid = str(src.get("id") or "")
        sname = str(src.get("name") or "")
        spath = str(src.get("path") or "")
        for v in (sid, sname, spath, os.path.basename(spath), os.path.splitext(os.path.basename(spath))[0]):
            if v and v.lower() in {cand_low, cand_base, cand_stem}:
                return sid or None
    return sources[0]["id"] if len(sources) == 1 else None


_LIVE_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:"
    r"TẠ\s*P\s*CHÍ[^\n]{0,80}(?:\n+|\s{2,})|"
    r"TẠP\s+CHÍ\s+(?:NGHIÊN\s+CỨU\s+Y\s+HỌC|KHOA\s+HỌC[^\n]{0,60})(?:\n+|\s+)|"
    r"TCNCYH\s+\d+[^\n]{0,40}(?:\n+|\s+)|"
    r"Published\s+as\s+a\s+conference\s+paper[^\n]{0,80}(?:\n+|\s+)|"
    r"Preprint\.?\s+Under\s+review\.?(?:\n+|\s+)|"
    r"arXiv:\d{4}\.\d+(?:v\d+)?(?:\s*\[[^\]]+\])?(?:\s+\d{1,2}\s+\w+\s+\d{4})?(?:\n+|\s+)|"
    r"Proceedings\s+of\s+the\s+[^\n]{0,90}(?:\n+|\s{2,})|"
    r"IEEE\s+TRANSACTIONS\s+ON\s+[^\n]{0,90}(?:\n+|\s{2,})|"
    r"(?:ISSN|DOI)\s*[:.]\s*\S+(?:\n+|\s+)"
    r")+",
    re.IGNORECASE,
)


def _sanitize_live_quote(raw_text: Any, *, max_chars: int = 240) -> str:
    txt = str(raw_text or "").strip()
    if not txt:
        return ""
    stripped = _LIVE_RUNNING_HEADER_RE.sub("", txt).strip()
    if len(stripped) >= 24:
        txt = stripped
    return " ".join(txt.split())[:max_chars]


def _extract_live_pdf_targets(
    state: dict[str, Any],
    output: dict[str, Any],
    sources: list[dict[str, Any]],
    *,
    role: str,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Extracts compact real-time PDF target coordinates & quotes from the latest agent step."""
    pool: list[tuple[dict[str, Any], bool]] = []
    if role in {"summarizer", "fact_checker", "writer"}:
        for sp in (output.get("evidence_spans") or state.get("evidence_spans") or []):
            if isinstance(sp, dict):
                pool.append((sp, True))
    if role in {"reader", "summarizer", "fact_checker", "writer"}:
        for u in (output.get("source_units") or state.get("source_units") or []):
            if isinstance(u, dict):
                pool.append((u, False))
    for d in (output.get("retrieved_docs") or state.get("retrieved_docs") or []):
        if isinstance(d, dict):
            pool.append((d, False))

    targets: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()
    for item, is_cited in pool:
        raw_p = item.get("page_no") if item.get("page_no") is not None else item.get("page")
        try:
            page = int(raw_p)
        except (TypeError, ValueError):
            continue
        if page < 1:
            continue
        raw_q = item.get("quote") or item.get("text") or item.get("content") or ""
        quote = _sanitize_live_quote(raw_q, max_chars=320 if is_cited else 240)
        doc_ref = item.get("source_path") or item.get("doc_id") or item.get("document_id") or item.get("title") or ""
        cat_id = _match_source_catalog_id(doc_ref, sources)
        sig = (page, str(cat_id or doc_ref), quote[:48])
        if sig in seen:
            continue
        seen.add(sig)
        raw_bbox = item.get("bbox")
        bbox = None
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            try:
                nums = [round(float(raw_bbox[i]), 2) for i in range(4)]
                if nums[2] > nums[0] and nums[3] > nums[1]:
                    h = nums[3] - nums[1]
                    is_norm = max(abs(v) for v in nums) <= 1.5
                    # Reject giant full-page chunk bboxes so frontend never paints an entire page!
                    if (is_norm and h <= 0.36) or (not is_norm and h <= 300.0):
                        bbox = nums
            except (TypeError, ValueError):
                bbox = None
        targets.append({
            "page": page,
            "doc_id": str(item.get("doc_id") or item.get("document_id") or os.path.basename(str(doc_ref)) or ""),
            "catalog_id": cat_id,
            "quote": quote,
            "bbox": bbox,
            "unit_type": str(item.get("unit_type") or "text"),
            "extraction_method": str(item.get("extraction_method") or ""),
            "role": role,
            "is_cited": is_cited,
        })
        if len(targets) >= limit:
            break
    return targets


def _infer_next_active_dispatch(
    node: str,
    output: dict[str, Any],
    state: dict[str, Any],
    sources: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Predicts the specialist role(s) executing immediately next so UI reflects live work during long LLM/GPU calls."""
    pending = output.get("pending_tasks")
    if isinstance(pending, list) and pending:
        roles: list[str] = []
        tasks_out: list[dict[str, Any]] = []
        for t in pending[:6]:
            if not isinstance(t, dict):
                continue
            r = str(t.get("role") or "retrieval").strip().lower()
            if r not in roles:
                roles.append(r)
            meta = t.get("metadata") if isinstance(t.get("metadata"), dict) else {}
            tdoc = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip()
            tasks_out.append({
                "task_id": str(t.get("task_id") or ""),
                "role": r,
                "objective": str(t.get("objective") or "")[:120],
                "target_doc": os.path.basename(tdoc) if tdoc else "",
                "catalog_id": _match_source_catalog_id(tdoc, sources) if tdoc else None,
                "target_query": str(meta.get("target_query") or "")[:120],
            })
        if roles:
            return roles, tasks_out

    dec = output.get("agent_decision") if isinstance(output.get("agent_decision"), dict) else None
    if dec and dec.get("target_agent"):
        tgt = str(dec["target_agent"]).strip().lower()
        if tgt in {"scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"}:
            return [tgt], []

    role = _node_to_live_role(node)
    if role == "scout":
        return ["retrieval"], []
    if role == "retrieval":
        return ["reader"], []
    if role == "reader":
        return ["summarizer"], []
    if role == "summarizer":
        return ["fact_checker"], []
    if role == "fact_checker":
        if output.get("evidence_gaps") and str(output.get("fact_check_label") or "").lower() != "support":
            return ["retrieval"], []
        return ["writer"], []
    if role == "writer":
        return [], []
    return ["retrieval"], []


def _build_live_step_snapshot(
    node: str,
    output: dict[str, Any],
    state: dict[str, Any],
    sources: list[dict[str, Any]],
    *,
    step: int,
    elapsed: float,
) -> dict[str, Any]:
    role = _node_to_live_role(node)
    targets = _extract_live_pdf_targets(state, output, sources, role=role, limit=8)
    next_roles, dispatched_tasks = _infer_next_active_dispatch(node, output, state, sources)
    executed_roles: list[str] = []
    for ev in output.get("reasoning_trace") or []:
        if isinstance(ev, dict) and isinstance(ev.get("executed_roles"), list):
            for r in ev["executed_roles"]:
                rs = str(r).strip().lower()
                if rs and rs not in executed_roles:
                    executed_roles.append(rs)
    active_roles = executed_roles or ([role] if role != "supervisor" else (next_roles or ["supervisor"]))
    pages = sorted({t["page"] for t in targets if isinstance(t.get("page"), int)})
    v_claims = state.get("verified_claims") or []
    r_claims = state.get("rejected_claims") or []
    return {
        "step": int(step),
        "node": str(node),
        "role": role,
        "active_roles": active_roles,
        "next_active_roles": next_roles,
        "dispatched_tasks": dispatched_tasks,
        "round_index": int(state.get("retry_count") or 0),
        "duration_sec": elapsed,
        "timestamp": round(time.time(), 3),
        "pages": pages,
        "targets": targets,
        "stats": {
            "retrieved_count": len(state.get("retrieved_docs") or []),
            "source_units_count": len(state.get("source_units") or []),
            "claims_count": len(state.get("claims") or []),
            "support_count": len(v_claims),
            "reject_count": len(r_claims),
            "gap_count": len(state.get("evidence_gaps") or []),
            "fact_check_label": state.get("fact_check_label"),
        },
    }


def _compact_snapshot_for_trace(snap: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": snap["step"],
        "node": snap["node"],
        "role": snap["role"],
        "active_roles": snap["active_roles"],
        "next_active_roles": snap["next_active_roles"],
        "dispatched_tasks": snap["dispatched_tasks"][:4],
        "round_index": snap["round_index"],
        "pages": snap["pages"][:6],
        "targets": snap["targets"][:6],
        "stats": snap["stats"],
    }


def _build_initial_live_progress(
    run_id: str,
    query: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "status": "processing",
        "step": 0,
        "round_index": 0,
        "active_node": "planner_node",
        "active_roles": ["scout"],
        "next_active_roles": ["scout", "retrieval"],
        "dispatched_tasks": [],
        "pages": [1],
        "targets": [],
        "stats": {
            "retrieved_count": 0,
            "source_units_count": 0,
            "claims_count": 0,
            "support_count": 0,
            "reject_count": 0,
            "gap_count": 0,
            "fact_check_label": None,
        },
        "documents": [
            {"id": s.get("id"), "name": s.get("name")}
            for s in sources
            if isinstance(s, dict)
        ],
        "events": [
            {
                "step": 0,
                "node": "planner_node",
                "role": "scout",
                "active_roles": ["scout"],
                "next_active_roles": ["retrieval"],
                "round_index": 0,
                "pages": [1],
                "duration_sec": 0.0,
                "timestamp": round(time.time(), 3),
                "label": f"Đang phân tích câu hỏi & định tuyến tài liệu...",
                "dispatched_tasks": [],
                "targets": [],
            }
        ],
        "updated_at": round(time.time(), 3),
    }


@dataclass(frozen=True)
class _ComparisonExecution:
    budget: ComparisonBudget
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)


class ResearchRunService:
    def __init__(self):
        self.tasks: dict[str, asyncio.Task[ResearchResult]] = {}
        self._comparisons: dict[str, _ComparisonExecution] = {}
        self._token_ledgers: dict[str, RunTokenLedger] = {}
        self._live_progress: dict[str, dict[str, Any]] = {}

    def get_live_progress(self, run_id: str) -> dict[str, Any] | None:
        snap = self._live_progress.get(run_id)
        return deepcopy(snap) if isinstance(snap, dict) else None

    def _record_live_progress(self, run_id: str, snapshot: dict[str, Any]) -> None:
        self._live_progress[run_id] = snapshot
        if len(self._live_progress) > 48:
            for old_id in list(self._live_progress.keys()):
                if old_id != run_id and old_id not in self.tasks:
                    self._live_progress.pop(old_id, None)
                    if len(self._live_progress) <= 32:
                        break

    async def cancel(self, run_id: str) -> str | None:
        status = await asyncio.to_thread(db.cancel_run, run_id)
        execution = self._comparisons.get(run_id)
        if status == "cancelled" and execution:
            execution.cancelled.set()
            execution.budget.stopped.set()
        if status == "cancelled" and (ledger := self._token_ledgers.get(run_id)):
            ledger.close()
        return status

    async def start(self, request: ResearchRequest, *, stream: bool = False) -> ResearchRun:
        # Keep acceptance and scheduling together if the HTTP caller disconnects during admission.
        return await asyncio.shield(self._admit(request, stream))

    async def resume(
        self,
        source_run_id: str,
        *,
        config: RunConfig | None = None,
        mode: str | None = None,
    ) -> ResearchRun:
        """Creates a recovered run initialized from the latest persisted SQLite checkpoint."""
        record = await asyncio.to_thread(db.get_run, source_run_id)
        if not record:
            raise KeyError(f"Run '{source_run_id}' not found.")
        checkpoint = await asyncio.to_thread(db.get_latest_run_checkpoint, source_run_id)
        if not checkpoint:
            raise ValueError(f"Run '{source_run_id}' has no persisted checkpoints to resume from.")

        manifest_cfg: dict[str, Any] = {}
        for event in record.get("reasoning_trace") or []:
            if isinstance(event, dict) and event.get("action") == RUN_MANIFEST_ACTION:
                if isinstance(event.get("configuration"), dict):
                    manifest_cfg = dict(event["configuration"])
                break

        saved_agent_modes = (
            dict(manifest_cfg["agent_modes"])
            if isinstance(manifest_cfg.get("agent_modes"), dict)
            else None
        )
        effective_mode = mode if mode is not None else manifest_cfg.get("mode_override")
        run_cfg = config or RunConfig.capture(agent_modes=saved_agent_modes)
        if config is not None and saved_agent_modes and effective_mode is None:
            run_cfg = config.with_overrides(
                AGENT_RETRIEVAL_MODE=saved_agent_modes.get("retrieval", config.AGENT_RETRIEVAL_MODE),
                AGENT_READER_MODE=saved_agent_modes.get("reader", config.AGENT_READER_MODE),
                AGENT_SUMMARIZER_MODE=saved_agent_modes.get("summarizer", config.AGENT_SUMMARIZER_MODE),
                AGENT_FACTCHECKER_MODE=saved_agent_modes.get(
                    "fact_checker",
                    saved_agent_modes.get("factchecker", config.AGENT_FACTCHECKER_MODE),
                ),
                AGENT_WRITER_MODE=saved_agent_modes.get("writer", config.AGENT_WRITER_MODE),
            )

        ckpt_state = dict(checkpoint.get("state") or {})
        doc_ids = tuple(d for d in (record.get("document_ids") or []) if isinstance(d, str) and d)
        ckpt_scope = [
            item for item in (ckpt_state.get("document_scope") or [])
            if isinstance(item, dict)
        ]
        if not doc_ids and ckpt_scope:
            doc_ids = tuple(
                str(item["id"])
                for item in ckpt_scope
                if isinstance(item.get("id"), str) and item.get("id") and item.get("catalogued", True)
            )
        ckpt_paths = list(ckpt_state.get("pdf_paths") or [])
        if not ckpt_paths and ckpt_scope:
            ckpt_paths = [str(item["path"]) for item in ckpt_scope if isinstance(item.get("path"), str) and item.get("path")]
            if ckpt_paths:
                ckpt_state["pdf_paths"] = ckpt_paths
                ckpt_state.setdefault("pdf_path", ckpt_paths[0])
        pdf_path = ckpt_state.get("pdf_path") or (ckpt_paths[0] if ckpt_paths else None)
        saved_chat_history = [
            dict(turn) for turn in (ckpt_state.get("chat_history") or [])
            if isinstance(turn, dict)
        ]
        saved_answer_lang = ckpt_state.get("answer_language")
        comparison_plan = bool(manifest_cfg.get("comparison_plan_requested", False))
        retrieval_cfg = manifest_cfg.get("retrieval") if isinstance(manifest_cfg.get("retrieval"), dict) else {}
        limits_cfg = manifest_cfg.get("limits") if isinstance(manifest_cfg.get("limits"), dict) else {}
        saved_policy = resolve_parallel_policy(
            retrieval_cfg.get("parallel_requested") if "parallel_policy" not in retrieval_cfg else None,
            retrieval_cfg.get("parallel_policy"),
        )
        parallel_retrieval = (
            True if saved_policy == ParallelPolicy.ENABLED
            else (False if saved_policy == ParallelPolicy.DISABLED else None)
        )
        auto_scout = bool(manifest_cfg.get("auto_scout_requested", False))
        max_reflection_loops = limits_cfg.get("requested_reflection_loops")
        if max_reflection_loops is None and "max_reflection_loops" in ckpt_state:
            max_reflection_loops = ckpt_state.get("max_reflection_loops")
        token_budget = manifest_cfg.get("token_budget")
        comparison_timeout_seconds = float(
            manifest_cfg.get("comparison_timeout_seconds") or DEFAULT_COMPARISON_TIMEOUT_SECONDS
        )
        # Legacy checkpoints saved before Hub mode lack `supervisor_mode`; preserve `"pipeline"` for them.
        saved_supervisor_mode = str(
            ckpt_state.get("supervisor_mode")
            or manifest_cfg.get("supervisor_mode")
            or "pipeline"
        )
        saved_strategy_switch = bool(ckpt_state.get("enable_retrieval_strategy_switch", False))
        start_at_node = resolve_next_node_after_checkpoint(
            checkpoint.get("node_name"),
            ckpt_state,
            comparison_plan=comparison_plan,
            supervisor_mode=saved_supervisor_mode,
        )

        request = ResearchRequest(
            query=str(ckpt_state.get("query") or record.get("question") or ""),
            config=run_cfg,
            mode=effective_mode,
            document_ids=doc_ids,
            pdf_path=pdf_path if not doc_ids else None,
            auto_scout=auto_scout,
            max_reflection_loops=max_reflection_loops,
            chat_history=saved_chat_history,
            parallel_retrieval=parallel_retrieval,
            parallel_policy=saved_policy,
            comparison_plan=comparison_plan,
            comparison_timeout_seconds=comparison_timeout_seconds,
            token_budget=token_budget,
            answer_language=saved_answer_lang,
            supervisor_mode=saved_supervisor_mode,
            enable_retrieval_strategy_switch=saved_strategy_switch,
            session_id=record.get("session_id"),
            resume_state=ckpt_state,
            resumed_from_run_id=source_run_id,
            resumed_from_step=checkpoint.get("step_index"),
            resumed_from_node=checkpoint.get("node_name"),
            resume_start_at_node=start_at_node,
        )
        return await self.start(request)

    async def _admit(self, request: ResearchRequest, stream: bool) -> ResearchRun:
        resume_paths = (
            [p for p in (request.resume_state.get("pdf_paths") or []) if isinstance(p, str) and p]
            if isinstance(request.resume_state, dict)
            else []
        )
        if not request.document_ids and len(resume_paths) > 1:
            sources = await asyncio.to_thread(_resolve_paths, resume_paths)
        else:
            sources = await asyncio.to_thread(_resolve_selection, request.document_ids, request.pdf_path)
        has_checkpoint_evidence = bool(
            isinstance(request.resume_state, dict)
            and (request.resume_state.get("source_units") or request.resume_state.get("retrieved_docs"))
        )
        scout_enabled = request.auto_scout and not sources and not has_checkpoint_evidence
        waiting = not sources and not scout_enabled and not has_checkpoint_evidence
        raw_sup_mode = str(
            request.supervisor_mode
            if request.supervisor_mode is not None
            else getattr(request.config, "SUPERVISOR_MODE", "hub")
        ).strip().lower()
        effective_supervisor_mode = (
            raw_sup_mode if raw_sup_mode in {"pipeline", "hub", "hybrid_p2p"} else "hub"
        )
        resolved_parallel_policy = resolve_parallel_policy(request.parallel_retrieval, request.parallel_policy)
        initial_independent_count = max(
            len(sources),
            len(supervisor_planner.plan_query(request.query).sub_queries),
        )
        admission = manifest_event(
            request.config, mode=request.mode, auto_scout=request.auto_scout, scout_enabled=scout_enabled,
            reflection_loops=request.max_reflection_loops, parallel_retrieval=request.parallel_retrieval,
            parallel_policy=resolved_parallel_policy,
            independent_task_count=initial_independent_count,
            comparison_plan=request.comparison_plan,
            token_budget=request.token_budget,
            supervisor_mode=effective_supervisor_mode,
        )
        traces = [admission]
        if request.resumed_from_run_id:
            if isinstance(request.resume_state, dict):
                prior_graph_traces = [
                    deepcopy(entry)
                    for entry in (request.resume_state.get("reasoning_trace") or [])
                    if isinstance(entry, dict)
                    and entry.get("action") not in {RUN_MANIFEST_ACTION, "run_resumed_from_checkpoint"}
                ]
                traces.extend(prior_graph_traces)
            traces.append({
                "action": "run_resumed_from_checkpoint",
                "source_run_id": request.resumed_from_run_id,
                "resumed_from_step": request.resumed_from_step,
                "resumed_from_node": request.resumed_from_node,
                "resume_start_at_node": request.resume_start_at_node,
            })
        comparison_query = (
            admission["configuration"]["comparison_plan_enabled"]
            and supervisor_planner.plan_query(request.query).is_comparative_query
        )
        requested_doc_count = len(set(request.document_ids))
        missing_comparison_source = comparison_query and requested_doc_count >= 2 and len(sources) < requested_doc_count
        comparison = comparison_query and not missing_comparison_source and (
            scout_enabled or supervisor_planner.plan_document_comparison({
                "pdf_paths": [source["path"] for source in sources], "is_comparative_query": True,
            }) is not None
        )
        if comparison:
            admission["configuration"]["comparison_timeout_seconds"] = request.comparison_timeout_seconds
        report = None
        if missing_comparison_source:
            admission["configuration"]["auto_scout_enabled"] = False
            refusal = incomplete_comparison("selected_source_unavailable")
            report = refusal["final_report"]
            traces.extend(refusal["reasoning_trace"])
            traces.append({"action": "run_outcome", "answer_status": refusal["answer_status"]})
        elif waiting:
            lang_bundle = resolve_language_bundle(
                request.query,
                explicit_answer_language=request.answer_language,
            )
            w_lang = lang_bundle["answer_language"]
            w_msg = localized_status_message("WAITING_FOR_DOCUMENT", language=w_lang, query=request.query)
            if w_lang == "en":
                report = f"# System Notice\n\n> **Status:** `WAITING_FOR_DOCUMENT`\n\n{w_msg}"
            else:
                report = WAITING_REPORT
            traces.append({"action": "waiting_for_document", "message": w_msg})
        terminal = waiting or missing_comparison_source
        record = await asyncio.to_thread(
            db.save_run,
            run_id=f"run_{uuid.uuid4().hex[:10]}",
            question=request.query,
            status="completed" if terminal else "processing",
            final_report=report,
            reasoning_trace=traces,
            session_id=request.session_id,
            documents=sources,
        )
        steps = asyncio.Queue() if stream else None
        if terminal:
            if steps is not None:
                steps.put_nowait(None)
            return ResearchRun(record, None, steps)

        execution = None
        if comparison:
            execution = _ComparisonExecution(ComparisonBudget(time.monotonic() + request.comparison_timeout_seconds))
            self._comparisons[record["id"]] = execution
        with (
            capture_worker_observations(),
            use_comparison_budget(execution.budget if execution else None),
            capture_token_usage(request.token_budget) as ledger,
        ):
            self._token_ledgers[record["id"]] = ledger
            self._record_live_progress(record["id"], _build_initial_live_progress(record["id"], request.query, sources))
            task = asyncio.create_task(self._execute(record["id"], request, sources, traces, steps, execution, ledger))
        self.tasks[record["id"]] = task
        return ResearchRun(record, task, steps)

    async def _execute(
        self,
        run_id: str,
        request: ResearchRequest,
        sources: list[dict[str, Any]],
        traces: list[dict[str, Any]],
        steps: asyncio.Queue[RunStep | None] | None,
        execution: _ComparisonExecution | None,
        ledger: RunTokenLedger,
    ) -> ResearchResult:
        run_started_monotonic = time.monotonic()
        paths = [source["path"] for source in sources]
        lang_bundle = resolve_language_bundle(
            request.query,
            explicit_answer_language=request.answer_language,
        )
        raw_sup_mode = str(
            request.supervisor_mode
            if request.supervisor_mode is not None
            else getattr(request.config, "SUPERVISOR_MODE", "hub")
        ).strip().lower()
        effective_supervisor_mode = (
            raw_sup_mode if raw_sup_mode in {"pipeline", "hub", "hybrid_p2p"} else "hub"
        )
        state: dict[str, Any] = {
            "run_id": run_id,
            "query": request.query,
            "query_language": lang_bundle["query_language"],
            "answer_language": lang_bundle["answer_language"],
            "source_language": lang_bundle["source_language"],
            "pdf_path": paths[0] if paths else None,
            "pdf_paths": paths,
            "document_scope": [
                {
                    "id": s["id"],
                    "name": s["name"],
                    "path": s["path"],
                    "sha256": s["sha256"],
                    "catalogued": bool(s.get("catalogued", False)),
                }
                for s in sources
            ],
            "retry_count": 0,
            "supervisor_mode": effective_supervisor_mode,
            "enable_retrieval_strategy_switch": bool(request.enable_retrieval_strategy_switch),
            "chat_history": request.chat_history,
        }
        if isinstance(request.resume_state, dict):
            for key in CHECKPOINT_STATE_KEYS:
                if key in request.resume_state and request.resume_state[key] is not None:
                    state[key] = deepcopy(request.resume_state[key])
            if paths:
                state["pdf_path"] = paths[0]
                state["pdf_paths"] = paths
        # Always bind the active executing `run_id` (and preserve `source_run_id` lineage when resuming).
        state["run_id"] = run_id
        if request.resumed_from_run_id:
            state["source_run_id"] = request.resumed_from_run_id
            if isinstance(state.get("pending_tasks"), list):
                rebound_tasks: list[Any] = []
                for item in state["pending_tasks"]:
                    if isinstance(item, dict):
                        tcopy = deepcopy(item)
                        prev_task_run = tcopy.get("run_id")
                        tcopy["run_id"] = run_id
                        if prev_task_run and prev_task_run != run_id:
                            tmeta = dict(tcopy.get("metadata") or {})
                            tmeta.setdefault("source_run_id", prev_task_run)
                            tcopy["metadata"] = tmeta
                        rebound_tasks.append(tcopy)
                    else:
                        rebound_tasks.append(item)
                state["pending_tasks"] = rebound_tasks
        if request.max_reflection_loops is not None:
            state["max_reflection_loops"] = request.max_reflection_loops
        deadline_at = execution.budget.deadline_at if execution else None
        remaining = max(0, deadline_at - time.monotonic()) if deadline_at is not None else None
        timeout = asyncio.timeout(remaining)
        watcher = None
        if execution:
            owner = asyncio.current_task()
            assert owner is not None

            async def interrupt():
                await execution.cancelled.wait()
                owner.cancel()

            watcher = asyncio.create_task(interrupt())
        try:
            async with timeout:
                if (
                    request.resume_start_at_node not in {END, "__end__"}
                    and await asyncio.to_thread(db.run_is_processing, run_id)
                ):
                    resolved_par_policy = resolve_parallel_policy(request.parallel_retrieval, request.parallel_policy)
                    effective_par_flag = should_enable_parallel_dispatch(
                        resolved_par_policy,
                        independent_task_count=max(
                            len(paths),
                            len(supervisor_planner.plan_query(request.query).sub_queries),
                        ),
                    )
                    graph_kwargs: dict[str, Any] = {
                        "mode": request.mode,
                        "run_config": request.config,
                        "auto_scout": request.auto_scout and not sources,
                        "parallel_retrieval": effective_par_flag if request.parallel_retrieval is not None else request.parallel_retrieval,
                        "comparison_plan": request.comparison_plan,
                    }
                    try:
                        _sig_params = inspect.signature(build_research_rag_graph).parameters
                        _accepts_sup = "supervisor_mode" in _sig_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()
                        )
                        _accepts_pol = "parallel_policy" in _sig_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()
                        )
                    except (TypeError, ValueError):
                        _accepts_sup = False
                        _accepts_pol = False
                    if _accepts_sup:
                        graph_kwargs["supervisor_mode"] = state.get("supervisor_mode") or effective_supervisor_mode
                    if _accepts_pol:
                        graph_kwargs["parallel_policy"] = resolved_par_policy
                    else:
                        graph_kwargs["parallel_retrieval"] = effective_par_flag
                    if request.auto_scout and sources:
                        graph_kwargs["allow_scout_handoff"] = True
                    if request.resume_start_at_node:
                        graph_kwargs["start_at_node"] = request.resume_start_at_node
                    graph = await asyncio.to_thread(build_research_rag_graph, **graph_kwargs)
                    start_time = time.monotonic()
                    step_counter = int(request.resumed_from_step or 0)
                    cumulative_graph_trace: list[dict[str, Any]] = [
                        deepcopy(entry)
                        for entry in (state.get("reasoning_trace") or [])
                        if isinstance(entry, dict)
                        and entry.get("action") not in {RUN_MANIFEST_ACTION, "run_resumed_from_checkpoint"}
                    ]
                    cumulative_agent_messages: list[dict[str, Any]] = [
                        deepcopy(msg)
                        for msg in (state.get("agent_messages") or [])
                        if isinstance(msg, dict)
                    ]
                    state["reasoning_trace"] = list(cumulative_graph_trace)
                    state["agent_messages"] = list(cumulative_agent_messages)
                    async with aclosing(graph.astream(state.copy(), stream_mode="updates")) as updates:
                        while await asyncio.to_thread(db.run_is_processing, run_id):
                            chunk = await anext(updates, None)
                            traces.extend(ledger.drain())
                            ledger.check()
                            if chunk is None:
                                break
                            now = time.monotonic()
                            elapsed = round(max(0.1, now - start_time), 1)
                            start_time = now
                            traces.extend(drain_worker_observations())
                            for node, output in chunk.items():
                                if not isinstance(output, dict):
                                    continue
                                added = None
                                if node == "scout_node" and (output.get("pdf_path") or output.get("pdf_paths")):
                                    found_paths = output.get("pdf_paths") or [output["pdf_path"]]
                                    if not sources:
                                        added = await asyncio.to_thread(_resolve_paths, found_paths)
                                        if not added:
                                            raise RuntimeError("Tài liệu Auto-Scout vừa tìm không còn truy cập được.")
                                        sources = added
                                        paths = [source["path"] for source in sources]
                                    else:
                                        existing_path_set = {source["path"] for source in sources}
                                        resolved_found = await asyncio.to_thread(_resolve_paths, found_paths)
                                        newly_added = [s for s in resolved_found if s["path"] not in existing_path_set]
                                        if newly_added:
                                            sources = [*sources, *newly_added]
                                            paths = [source["path"] for source in sources]
                                            added = sources
                                raw_node_traces = [
                                    deepcopy(trace) for trace in output.get("reasoning_trace") or []
                                    if isinstance(trace, dict)
                                ]
                                node_traces = deepcopy(raw_node_traces)
                                catalogued = [source for source in sources if source["catalogued"]]
                                pin_answer_figures(node_traces, catalogued, paths)
                                for trace in node_traces:
                                    trace.update(duration=f"{elapsed}s", duration_sec=elapsed, timestamp=time.time())
                                traces.extend(node_traces)
                                cumulative_graph_trace.extend(raw_node_traces)
                                raw_node_messages = [
                                    deepcopy(msg) for msg in output.get("agent_messages") or []
                                    if isinstance(msg, dict)
                                ]
                                cumulative_agent_messages.extend(raw_node_messages)
                                state.update(output)
                                state["reasoning_trace"] = list(cumulative_graph_trace)
                                state["agent_messages"] = list(cumulative_agent_messages)
                                step_counter += 1
                                live_snap = _build_live_step_snapshot(
                                    node, output, state, sources, step=step_counter, elapsed=elapsed
                                )
                                if node_traces:
                                    node_traces[-1]["live_pdf_snapshot"] = _compact_snapshot_for_trace(live_snap)
                                prev_lp = self._live_progress.get(run_id) or _build_initial_live_progress(run_id, request.query, sources)
                                prev_events = list(prev_lp.get("events") or [])
                                prev_events.append({
                                    "step": live_snap["step"],
                                    "node": live_snap["node"],
                                    "role": live_snap["role"],
                                    "active_roles": live_snap["active_roles"],
                                    "next_active_roles": live_snap["next_active_roles"],
                                    "dispatched_tasks": live_snap["dispatched_tasks"],
                                    "round_index": live_snap["round_index"],
                                    "pages": live_snap["pages"],
                                    "duration_sec": live_snap["duration_sec"],
                                    "timestamp": live_snap["timestamp"],
                                    "targets": live_snap["targets"][:4],
                                    "stats": live_snap["stats"],
                                })
                                self._record_live_progress(run_id, {
                                    "run_id": run_id,
                                    "status": "processing",
                                    "step": live_snap["step"],
                                    "round_index": live_snap["round_index"],
                                    "active_node": live_snap["node"],
                                    "active_roles": live_snap["active_roles"],
                                    "next_active_roles": live_snap["next_active_roles"],
                                    "dispatched_tasks": live_snap["dispatched_tasks"],
                                    "pages": live_snap["pages"] or prev_lp.get("pages") or [1],
                                    "targets": live_snap["targets"] or prev_lp.get("targets") or [],
                                    "stats": live_snap["stats"],
                                    "documents": [{"id": s.get("id"), "name": s.get("name")} for s in sources if isinstance(s, dict)],
                                    "events": prev_events[-36:],
                                    "updated_at": live_snap["timestamp"],
                                })
                                schema_snap = state.get("document_schema") or {}
                                checkpoint_state = {
                                    key: state.get(key)
                                    for key in CHECKPOINT_STATE_KEYS
                                    if key in state
                                }
                                await asyncio.to_thread(
                                    db.save_run_checkpoint,
                                    run_id,
                                    step_counter,
                                    node,
                                    checkpoint_state,
                                    evidence_store=schema_snap.get("evidence_store"),
                                    dag_state=schema_snap.get("research_dag"),
                                )
                                progress = [
                                    event for event in traces
                                    if not (execution or ledger.limit is not None)
                                    or event.get("action") not in {"citation_audit", "answer_figures"}
                                ]
                                accepted = await asyncio.to_thread(
                                    db.update_run_result, run_id, status="processing",
                                    reasoning_trace=progress, documents=added, deadline_at=deadline_at,
                                )
                                if not accepted:
                                    break
                                if steps is not None:
                                    steps.put_nowait(RunStep(node, output, node_traces))

                traces.extend(drain_worker_observations())
                traces.extend(ledger.drain())
                ledger.check()
                spans = state.get("evidence_spans") or []
                # The stream may still be reading the node traces queued during execution.
                traces = deepcopy(traces)
                await asyncio.to_thread(pin_citation_provenance, traces, state, sources)
                comparison = comparison_schedule(traces) if request.comparison_plan else None
                if comparison and state.get("answer_status") != "INSUFFICIENT_EVIDENCE":
                    cited = {ref.get("catalog_id") for ref in get_citation_audit(traces).get("references", [])}
                    reason = None
                    if comparison.get("stage") != COMPARISON_REVIEW or comparison.get("status") != "COMPLETED":
                        reason = "comparison_review_incomplete"
                    elif not cited.issuperset(source["id"] for source in sources):
                        reason = "source_snapshot_unconfirmed"
                    if reason:
                        refusal = incomplete_comparison(reason)
                        state.update(refusal)
                        spans = []
                        traces = [event for event in traces if event.get("action") not in {"citation_audit", "answer_figures"}]
                        traces.extend(refusal["reasoning_trace"])
                final_ans_status = state.get("answer_status")
                if is_pre_research_control_status(final_ans_status):
                    final_v_status = None
                    final_v_summary = {}
                else:
                    raw_vs = state.get("verification_status")
                    raw_vsum = state.get("verification_summary") if isinstance(state.get("verification_summary"), dict) else None
                    if raw_vs and raw_vsum:
                        final_v_status = str(raw_vs)
                        final_v_summary = dict(raw_vsum)
                    else:
                        v_claims_s = list(state.get("verified_claims") or [])
                        r_claims_s = list(state.get("rejected_claims") or [])
                        c_cnt = sum(
                            1 for r in r_claims_s
                            if isinstance(r, dict) and str(r.get("status") or "").strip().lower() in {"contradict", "contradicted", "refuted"}
                        )
                        v_st_enum, final_v_summary = resolve_verification_status(
                            supported_count=len(v_claims_s),
                            contradicted_count=c_cnt,
                            insufficient_count=len(r_claims_s) - c_cnt,
                            evidence_gap_count=len(state.get("evidence_gaps") or []),
                            fact_check_label=state.get("fact_check_label"),
                            answer_status=final_ans_status,
                            processing_status=state.get("processing_status"),
                            verification_complete=not bool(state.get("verification_incomplete")),
                            budget_exhausted=bool(state.get("budget_exhausted")),
                            critic_action=state.get("critic_action"),
                            verification_error=state.get("verification_error"),
                        )
                        final_v_status = v_st_enum.value
                def _count_real_llm_calls(trace_items: list[dict[str, Any]]) -> int:
                    tok_calls = sum(1 for ev in trace_items if isinstance(ev, dict) and ev.get("action") == TOKEN_USAGE_ACTION)
                    if tok_calls > 0:
                        return tok_calls
                    prov_calls = sum(
                        1 for ev in trace_items
                        if isinstance(ev, dict) and ev.get("action") in {PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION}
                    )
                    return prov_calls

                def _count_real_rounds(trace_items: list[dict[str, Any]], st_obj: dict[str, Any]) -> int:
                    max_r = int(st_obj.get("retry_count") or 0) + 1
                    for ev in trace_items:
                        if isinstance(ev, dict) and ev.get("action") not in {
                            RUN_MANIFEST_ACTION, WORKER_INFERENCE_ACTION, TOKEN_USAGE_ACTION, PROVIDER_INFERENCE_ACTION, "run_outcome",
                        }:
                            rc = ev.get("retry_count")
                            if isinstance(rc, int) and rc >= 0:
                                max_r = max(max_r, rc + 1)
                    return max_r

                observed_elapsed_ms = max(0, int(round((time.monotonic() - run_started_monotonic) * 1000)))
                observed_llm_calls = _count_real_llm_calls(traces)
                observed_rounds = _count_real_rounds(traces, state)
                outcome_event: dict[str, Any] = {
                    "action": "run_outcome",
                    "verification_status": final_v_status,
                    "verification_summary": final_v_summary,
                    "llm_calls": observed_llm_calls,
                    "rounds": observed_rounds,
                    "elapsed_ms": observed_elapsed_ms,
                }
                if final_ans_status:
                    outcome_event["answer_status"] = final_ans_status
                traces.append(outcome_event)
            accepted = await asyncio.to_thread(
                db.update_run_result, run_id, status="completed", final_report=state.get("final_report") or "",
                verified_claims=state.get("verified_claims"), rejected_claims=state.get("rejected_claims"),
                evidence_spans=spans, reasoning_trace=traces, deadline_at=deadline_at,
            )
            if run_id in self._live_progress:
                done_lp = dict(self._live_progress[run_id])
                done_lp["status"] = "completed"
                done_lp["active_roles"] = ["writer"]
                done_lp["next_active_roles"] = []
                done_lp["updated_at"] = round(time.time(), 3)
                self._record_live_progress(run_id, done_lp)
            if not accepted and deadline_at is not None and time.monotonic() >= deadline_at:
                raise ScheduleTimeoutError("Comparison run timed out.")
        except asyncio.CancelledError:
            if execution is None or not execution.cancelled.is_set():
                await asyncio.to_thread(db.cancel_run, run_id)
                raise
        except Exception as exc:
            traces.extend(drain_worker_observations())
            traces.extend(ledger.drain())
            fail_elapsed_ms = max(0, int(round((time.monotonic() - run_started_monotonic) * 1000)))
            fail_llm_calls = sum(1 for ev in traces if isinstance(ev, dict) and ev.get("action") == TOKEN_USAGE_ACTION) or sum(
                1 for ev in traces
                if isinstance(ev, dict) and ev.get("action") in {PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION}
            )
            fail_rounds = max(
                [int(state.get("retry_count") or 0) + 1]
                + [
                    int(ev.get("retry_count") or 0) + 1
                    for ev in traces
                    if isinstance(ev, dict) and isinstance(ev.get("retry_count"), int)
                ]
            )
            if budget_stop := ledger.stop_status:
                traces = [
                    event for event in traces
                    if event.get("action") not in {"citation_audit", "answer_figures", "run_outcome"}
                ]
                v_fail_st, v_fail_sum = resolve_verification_status(
                    answer_status=budget_stop,
                    processing_status="VERIFICATION_FAILED",
                    verification_complete=False,
                    budget_exhausted=True,
                    verification_error=budget_stop,
                )
                traces.append({
                    "action": "run_outcome",
                    "answer_status": budget_stop,
                    "verification_status": v_fail_st.value,
                    "verification_summary": v_fail_sum,
                    "llm_calls": fail_llm_calls,
                    "rounds": fail_rounds,
                    "elapsed_ms": fail_elapsed_ms,
                })
                error = budget_stop
            elif execution and (timeout.expired() or isinstance(exc, ScheduleTimeoutError)):
                execution.budget.stopped.set()
                traces = [
                    event for event in traces
                    if event.get("action") not in {"citation_audit", "answer_figures", "run_outcome"}
                ]
                v_fail_st, v_fail_sum = resolve_verification_status(
                    answer_status="TIMED_OUT",
                    processing_status="VERIFICATION_FAILED",
                    verification_complete=False,
                    verification_error="Comparison run timed out.",
                )
                traces.append({
                    "action": "run_outcome",
                    "answer_status": "TIMED_OUT",
                    "verification_status": v_fail_st.value,
                    "verification_summary": v_fail_sum,
                    "llm_calls": fail_llm_calls,
                    "rounds": fail_rounds,
                    "elapsed_ms": fail_elapsed_ms,
                })
                error = "Comparison run timed out."
            else:
                logger.exception("Research run %s failed", run_id)
                error = str(exc) or type(exc).__name__
                v_fail_st, v_fail_sum = resolve_verification_status(
                    answer_status="VERIFICATION_FAILED",
                    processing_status="VERIFICATION_FAILED",
                    verification_complete=False,
                    verification_error=error,
                )
                traces.append({
                    "action": "run_outcome",
                    "answer_status": "VERIFICATION_FAILED",
                    "verification_status": v_fail_st.value,
                    "verification_summary": v_fail_sum,
                    "llm_calls": fail_llm_calls,
                    "rounds": fail_rounds,
                    "elapsed_ms": fail_elapsed_ms,
                })
            await asyncio.to_thread(
                db.update_run_result, run_id, status="failed", reasoning_trace=traces, error=error,
            )
        finally:
            ledger.close()
            try:
                if execution:
                    execution.budget.stopped.set()
                if watcher:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
            finally:
                self._comparisons.pop(run_id, None)
                self._token_ledgers.pop(run_id, None)
                self.tasks.pop(run_id, None)
                if steps is not None:
                    steps.put_nowait(None)

        record = await asyncio.to_thread(db.get_run, run_id)
        record = record or {"id": run_id, "status": "cancelled"}
        return ResearchResult(record, state if record["status"] == "completed" else {})
