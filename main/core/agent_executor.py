"""
Phase 4B: AgentTaskAdapter & AgentTaskExecutor with Atomic Commit and Idempotent Resume.

Bridges protocol-level `AgentTask` / `ProposedSubTask` work orders cleanly onto the validated
`ResearchTask` / `TaskScheduler` runtime without breaking existing scheduler contracts:
  1. `AgentTaskAdapter`: maps `task_id -> id`, `depends_on_success`, `depends_on_terminal`,
     `status -> TaskStatus`, priority ordering, remaining `deadline_at -> timeout_seconds`,
     and reconciles scheduler task state against committed `committed_task_commits` on resume.
  2. `AgentTaskExecutor`: dispatches specialist runners by role via `TaskScheduler`, validates
     outputs, computes a deterministic `commit_id`, and commits atomically to state/evidence_store
     so interrupted runs resume idempotently with zero duplicate tasks or re-executed commits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import threading
import time
from typing import Any

from core.agent_protocol import (
    AgentResult,
    AgentTask,
    compact_result_summary,
    make_agent_message,
    normalize_decision_dict,
    resolve_terminal_task_status,
)
from core.comparison_plan import run_coro_sync
from core.evidence_store import EvidenceStore
from core.research_dag import merge_parallel_branch_results
from core.research_tasks import ResearchTask, TaskStatus
from core.task_scheduler import (
    GLOBAL_PROCESS_CONCURRENCY_LIMITER,
    MAX_PER_RUN_CONCURRENT_TASKS,
    TaskCancelledError,
    TaskOutcome,
    TaskPolicy,
    TaskScheduler,
    raise_if_task_cancelled,
    run_in_thread_cancellable,
)


class TaskExecutionValidationError(ValueError):
    """Raised when a specialist runner returns an invalid payload before atomic commit."""


def compute_commit_id(
    *,
    run_id: str | None,
    task_id: str,
    role: str,
    round_index: int = 0,
    output_summary: Mapping[str, Any] | None = None,
) -> str:
    """Computes a stable deterministic commit_id for idempotent checkpoint reconciliation."""
    basis = json.dumps(
        [
            str(run_id or "").strip(),
            str(task_id or "").strip(),
            str(role or "").strip().lower(),
            int(round_index or 0),
            dict(sorted((str(k), str(v)) for k, v in (output_summary or {}).items())),
        ],
        ensure_ascii=False,
    )
    return f"cmt_{sha256(basis.encode('utf-8')).hexdigest()[:14]}"


def _to_task_status(raw_status: str | None) -> TaskStatus:
    resolved = resolve_terminal_task_status(raw_status)
    if resolved is not None:
        return TaskStatus(resolved)
    key = str(raw_status or "pending").strip().upper()
    if key in {s.value for s in TaskStatus}:
        return TaskStatus(key)
    return TaskStatus.PENDING


@dataclass
class AdaptedTaskBatch:
    """Result of adapting protocol `AgentTask`s into `TaskScheduler`-ready `ResearchTask`s."""

    research_tasks: list[ResearchTask] = field(default_factory=list)
    policies: dict[str, TaskPolicy] = field(default_factory=dict)
    task_by_id: dict[str, AgentTask] = field(default_factory=dict)
    ordered_tasks: list[AgentTask] = field(default_factory=list)
    skipped_committed_ids: list[str] = field(default_factory=list)
    expired_deadline_ids: list[str] = field(default_factory=list)
    invalid_dependency_errors: dict[str, str] = field(default_factory=dict)
    external_sentinels: dict[str, ResearchTask] = field(default_factory=dict)


class AgentTaskAdapter:
    """
    Translates protocol `AgentTask` objects to `ResearchTask` + `TaskPolicy` for `TaskScheduler`
    while reconciling committed vs uncommitted work and recomputing remaining deadlines on resume.
    """

    @staticmethod
    def to_research_tasks(
        agent_tasks: Iterable[AgentTask | Mapping[str, Any]],
        *,
        committed_commits: Mapping[str, Mapping[str, Any]] | None = None,
        external_task_statuses: Mapping[str, TaskStatus | str] | None = None,
        now_epoch: float | None = None,
        default_timeout_seconds: float = 75.0,
    ) -> AdaptedTaskBatch:
        raw_list = [
            t if isinstance(t, AgentTask) else AgentTask.from_dict(t)
            for t in (agent_tasks or ())
        ]
        # Stable priority sort: higher priority enters TaskScheduler ready queue first.
        ordered = [
            t
            for _, t in sorted(
                enumerate(raw_list),
                key=lambda pair: (-int(pair[1].priority or 0), pair[0]),
            )
        ]

        committed_map = dict(committed_commits or {})
        ext_status_map: dict[str, TaskStatus] = {}
        for tid, st in (external_task_statuses or {}).items():
            ext_status_map[str(tid)] = st if isinstance(st, TaskStatus) else _to_task_status(str(st))
        for tid, rec in committed_map.items():
            if isinstance(rec, Mapping) and str(rec.get("status") or "COMPLETED").upper() == "COMPLETED":
                ext_status_map[str(tid)] = TaskStatus.COMPLETED

        batch_ids = {t.task_id for t in ordered}
        now_ts = time.time() if now_epoch is None else float(now_epoch)

        batch = AdaptedTaskBatch(ordered_tasks=ordered)
        for t in ordered:
            batch.task_by_id[t.task_id] = t
            meta = t.metadata or {}
            try:
                max_retries = max(0, int(meta.get("max_retries") or 0))
            except (TypeError, ValueError):
                max_retries = 0
            try:
                retry_delay = max(0.0, float(meta.get("retry_delay_seconds") or 0.0))
            except (TypeError, ValueError):
                retry_delay = 0.0

            # 1. Reconcile task status with atomic commits (idempotent resume invariant)
            is_committed = (
                t.task_id in committed_map
                and isinstance(committed_map[t.task_id], Mapping)
                and bool(committed_map[t.task_id].get("commit_id"))
            )
            if is_committed:
                reconciled_status = TaskStatus.COMPLETED
                batch.skipped_committed_ids.append(t.task_id)
            else:
                raw_st = _to_task_status(t.status)
                # In-flight (`RUNNING`) or uncommitted `COMPLETED` tasks from a crashed process
                # MUST revert to `PENDING` so they re-execute cleanly without silent data loss.
                if raw_st in {TaskStatus.RUNNING, TaskStatus.COMPLETED}:
                    reconciled_status = TaskStatus.PENDING
                else:
                    reconciled_status = raw_st

            # 2. Recompute remaining timeout from wall-clock `deadline_at` on resume
            timeout_s: float | None = None
            if t.deadline_at is not None and reconciled_status == TaskStatus.PENDING:
                remaining = float(t.deadline_at) - now_ts
                if remaining <= 0.0:
                    reconciled_status = TaskStatus.CANCELLED
                    batch.expired_deadline_ids.append(t.task_id)
                else:
                    timeout_s = remaining
            elif t.deadline_seconds is not None and float(t.deadline_seconds) > 0:
                timeout_s = float(t.deadline_seconds)
            else:
                timeout_s = default_timeout_seconds

            batch.policies[t.task_id] = TaskPolicy(
                timeout_seconds=timeout_s,
                max_retries=max_retries,
                retry_delay_seconds=retry_delay,
            )

            # 3. Map explicit depends_on_success / depends_on_terminal + legacy `dependencies`
            dep_mode = str(meta.get("dependency_mode") or "success").strip().lower()
            raw_succ = list(t.depends_on_success)
            raw_term = list(t.depends_on_terminal)
            if not raw_succ and not raw_term and t.dependencies:
                if dep_mode == "terminal":
                    raw_term = list(t.dependencies)
                else:
                    raw_succ = list(t.dependencies)

            if t.task_id in raw_succ or t.task_id in raw_term:
                batch.invalid_dependency_errors[t.task_id] = f"Task {t.task_id!r} cannot depend on itself."
                batch.research_tasks.append(ResearchTask(id=t.task_id, status=TaskStatus.FAILED))
                continue

            succ_deps: list[str] = []
            term_deps: list[str] = []
            for dep in raw_succ:
                if dep not in batch_ids:
                    ext_st = ext_status_map.get(dep)
                    resolved_ext = ext_st if (ext_st is not None and ext_st.is_terminal) else TaskStatus.FAILED
                    batch.external_sentinels.setdefault(dep, ResearchTask(id=dep, status=resolved_ext))
                succ_deps.append(dep)
            for dep in raw_term:
                if dep not in batch_ids:
                    ext_st = ext_status_map.get(dep)
                    if ext_st is not None and ext_st.is_terminal:
                        batch.external_sentinels.setdefault(dep, ResearchTask(id=dep, status=ext_st))
                        term_deps.append(dep)
                    else:
                        batch.external_sentinels.setdefault(dep, ResearchTask(id=dep, status=TaskStatus.FAILED))
                        succ_deps.append(dep)
                else:
                    term_deps.append(dep)

            # ResearchPlan requires started/completed tasks to have READY dependencies; if a committed
            # task's upstream dependencies are somehow missing/non-terminal in a partial slice, keep
            # external sentinels as COMPLETED so ResearchPlan validates cleanly.
            if reconciled_status == TaskStatus.COMPLETED:
                for dep in (*succ_deps, *term_deps):
                    if dep in batch.external_sentinels and batch.external_sentinels[dep].status != TaskStatus.COMPLETED:
                        batch.external_sentinels[dep] = ResearchTask(id=dep, status=TaskStatus.COMPLETED)

            batch.research_tasks.append(
                ResearchTask(
                    id=t.task_id,
                    depends_on_success=tuple(dict.fromkeys(succ_deps)),
                    depends_on_terminal=tuple(dict.fromkeys(term_deps)),
                    status=reconciled_status,
                )
            )

        return batch


@dataclass
class AgentExecutionBatchResult:
    """Consolidated result of executing a batch of `AgentTask`s via `AgentTaskExecutor`."""

    outcomes: dict[str, TaskOutcome] = field(default_factory=dict)
    agent_results: dict[str, AgentResult] = field(default_factory=dict)
    committed_commits: dict[str, dict[str, Any]] = field(default_factory=dict)
    merged_state_update: dict[str, Any] = field(default_factory=dict)
    executed_task_ids: list[str] = field(default_factory=list)
    skipped_committed_ids: list[str] = field(default_factory=list)
    expired_deadline_ids: list[str] = field(default_factory=list)
    failed_task_ids: list[str] = field(default_factory=list)


class AgentTaskExecutor:
    """
    Executes adapted `AgentTask` batches by dispatching specialist runners per `role`
    through `TaskScheduler`, validating every result, and committing atomically with
    deterministic `commit_id`s for idempotent resume.
    """

    def __init__(
        self,
        runners: Mapping[str, Callable[[dict[str, Any]], dict[str, Any]]],
        *,
        max_concurrency: int = 2,
        run_timeout_seconds: float | None = 150.0,
        concurrency_limiter: Any | None = None,
    ):
        self._runners = {str(k).strip().lower(): v for k, v in runners.items()}
        self._max_concurrency = max(1, min(int(max_concurrency or 1), MAX_PER_RUN_CONCURRENT_TASKS))
        self._run_timeout_seconds = run_timeout_seconds
        self._concurrency_limiter = concurrency_limiter if concurrency_limiter is not None else GLOBAL_PROCESS_CONCURRENCY_LIMITER

    @asynccontextmanager
    async def _acquire_global_slot(self):
        limiter = self._concurrency_limiter
        if limiter is None:
            yield
            return
        async with limiter.slot():
            yield

    @staticmethod
    def _build_task_state(task: AgentTask, base_state: Mapping[str, Any]) -> dict[str, Any]:
        meta = task.metadata or {}
        scoped: dict[str, Any] = {
            **dict(base_state),
            "pending_tasks": [task.to_dict()],
        }
        target_doc = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip()
        if target_doc:
            scoped["pdf_path"] = target_doc
            scoped["pdf_paths"] = [target_doc]
        target_query = str(meta.get("target_query") or "").strip()
        if target_query:
            scoped["query"] = target_query
            scoped["sub_queries"] = [target_query]
        elif task.focus:
            scoped["sub_queries"] = list(task.focus)
        return scoped

    @staticmethod
    def _validate_runner_output(task: AgentTask, raw_output: Any) -> dict[str, Any]:
        if not isinstance(raw_output, dict):
            raise TaskExecutionValidationError(
                f"Runner for role {task.role!r} (task {task.task_id!r}) returned {type(raw_output).__name__}, expected dict."
            )
        return dict(raw_output)

    async def execute_tasks_async(
        self,
        agent_tasks: Iterable[AgentTask | Mapping[str, Any]],
        state: Mapping[str, Any],
        *,
        committed_commits: Mapping[str, Mapping[str, Any]] | None = None,
        external_task_statuses: Mapping[str, TaskStatus | str] | None = None,
        now_epoch: float | None = None,
        on_task_committed: Callable[[AgentTask, AgentResult, dict[str, Any]], None] | None = None,
    ) -> AgentExecutionBatchResult:
        commit_store: dict[str, dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (committed_commits if committed_commits is not None else (state.get("committed_task_commits") or {})).items()
            if isinstance(v, Mapping)
        }
        adapted = AgentTaskAdapter.to_research_tasks(
            agent_tasks,
            committed_commits=commit_store,
            external_task_statuses=external_task_statuses,
            now_epoch=now_epoch,
        )

        batch_result = AgentExecutionBatchResult(
            committed_commits=commit_store,
            skipped_committed_ids=list(adapted.skipped_committed_ids),
            expired_deadline_ids=list(adapted.expired_deadline_ids),
        )
        if not adapted.ordered_tasks:
            return batch_result

        commit_lock = threading.Lock()
        live_outputs: dict[str, dict[str, Any]] = {}
        executed_ids: list[str] = []

        # Rehydrate outputs from already-committed tasks so merge sees prior evidence without re-running them
        for tid in adapted.skipped_committed_ids:
            rec = commit_store.get(tid) or {}
            cached_out = rec.get("output")
            if isinstance(cached_out, Mapping):
                live_outputs[tid] = dict(cached_out)
            cached_res = rec.get("agent_result")
            if isinstance(cached_res, Mapping):
                batch_result.agent_results[tid] = AgentResult.from_dict(cached_res)

        all_plan_tasks = [*adapted.external_sentinels.values(), *adapted.research_tasks]
        eff_conc = min(self._max_concurrency, max(1, len(adapted.ordered_tasks)))
        scheduler = TaskScheduler(
            all_plan_tasks,
            max_concurrency=eff_conc,
            task_policies=adapted.policies,
            run_timeout_seconds=self._run_timeout_seconds,
        )

        async def _exec(rtask: ResearchTask, _deps: Mapping[str, TaskOutcome]) -> dict[str, Any]:
            atask = adapted.task_by_id[rtask.id]
            runner = self._runners.get(atask.role)
            if runner is None:
                raise KeyError(f"No specialist runner registered for role {atask.role!r}.")

            # Double-check commit store inside lock before running (idempotency guard)
            with commit_lock:
                existing = commit_store.get(atask.task_id)
                if existing and existing.get("commit_id"):
                    return dict(existing.get("output") or {})

            task_state = self._build_task_state(atask, state)
            async with self._acquire_global_slot():
                raise_if_task_cancelled(f"agent_executor:{atask.task_id}")
                raw_out = await run_in_thread_cancellable(runner, task_state)
                raise_if_task_cancelled(f"agent_executor_validate:{atask.task_id}")
                validated = self._validate_runner_output(atask, raw_out)

            # Atomic commit step: ONLY after validation succeeds and cancellation wasn't triggered!
            summary = compact_result_summary(atask.role, task_state, validated)
            cid = compute_commit_id(
                run_id=atask.run_id or (str(state.get("run_id") or "").strip() or None),
                task_id=atask.task_id,
                role=atask.role,
                round_index=atask.round_index,
                output_summary=summary,
            )
            dec_dict = normalize_decision_dict(
                atask.role,
                validated.get("agent_decision"),
                round_index=atask.round_index,
                task_id=atask.task_id,
            )
            a_result = AgentResult(
                task_id=atask.task_id,
                role=atask.role,
                status="completed",
                decision=dec_dict,
                summary=summary,
                tools_used=tuple(validated.get("tools_used") or ()),
                round_index=atask.round_index,
                parent_task_id=atask.parent_task_id,
                correlation_id=atask.correlation_id,
                run_id=atask.run_id or (str(state.get("run_id") or "").strip() or None),
                commit_id=cid,
            )
            commit_record = {
                "commit_id": cid,
                "task_id": atask.task_id,
                "role": atask.role,
                "status": "COMPLETED",
                "round_index": atask.round_index,
                "committed_at": round(time.time(), 3),
                "output": validated,
                "agent_result": a_result.to_dict(),
            }
            with commit_lock:
                if atask.task_id not in commit_store:
                    commit_store[atask.task_id] = commit_record
                    live_outputs[atask.task_id] = validated
                    batch_result.agent_results[atask.task_id] = a_result
                    executed_ids.append(atask.task_id)
            if on_task_committed is not None:
                on_task_committed(atask, a_result, commit_record)
            return validated

        raw_outcomes = await scheduler.run(_exec)

        # Collect outcomes strictly for tasks in this batch
        retrieval_branches: list[tuple[str, dict[str, Any]]] = []
        doc_path_by_branch: dict[str, str | None] = {}
        merged_units: list[dict[str, Any]] = []
        seen_unit_keys: set[tuple[Any, ...]] = set()
        messages: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

        for t in adapted.ordered_tasks:
            out = raw_outcomes[t.task_id]
            batch_result.outcomes[t.task_id] = out
            if out.status == TaskStatus.COMPLETED:
                payload = live_outputs.get(t.task_id) or (out.output if isinstance(out.output, dict) else {})
                if t.role == "retrieval":
                    retrieval_branches.append((t.task_id, payload))
                    doc_path_by_branch[t.task_id] = str((t.metadata or {}).get("target_doc_id") or (t.metadata or {}).get("target_pdf") or "") or None
                for u in payload.get("source_units") or []:
                    if isinstance(u, dict):
                        uk = (u.get("doc_id"), u.get("page_no"), u.get("id") or u.get("text"))
                        if uk not in seen_unit_keys:
                            seen_unit_keys.add(uk)
                            merged_units.append(u)
                for ev in payload.get("reasoning_trace") or []:
                    if isinstance(ev, dict):
                        traces.append(ev)
                if t.task_id in executed_ids:
                    messages.append(
                        make_agent_message(
                            sender=t.role,
                            recipient="supervisor",
                            kind="parallel_task_completed",
                            action="agent_task_committed",
                            reason=t.reason,
                            task_id=t.task_id,
                            parent_task_id=t.parent_task_id,
                            correlation_id=t.correlation_id,
                            run_id=t.run_id,
                            focus=t.focus,
                            summary={
                                "commit_id": (commit_store.get(t.task_id) or {}).get("commit_id"),
                                "role": t.role,
                            },
                            round_index=t.round_index,
                        )
                    )
            else:
                batch_result.failed_task_ids.append(t.task_id)
                err_name = type(out.error).__name__ if out.error else str(out.status)
                messages.append(
                    make_agent_message(
                        sender=t.role,
                        recipient="supervisor",
                        kind="parallel_task_failed" if out.status != TaskStatus.SKIPPED else "parallel_task_skipped",
                        action=f"agent_task_{str(out.status).lower()}",
                        reason=err_name,
                        task_id=t.task_id,
                        parent_task_id=t.parent_task_id,
                        correlation_id=t.correlation_id,
                        run_id=t.run_id,
                        focus=t.focus,
                        summary={"status": str(out.status), "error": err_name},
                        round_index=t.round_index,
                    )
                )

        merged_update: dict[str, Any] = {
            "committed_task_commits": dict(commit_store),
            "agent_messages": messages,
            "reasoning_trace": [
                *traces,
                {
                    "agent": "agent_task_executor",
                    "action": "agent_task_batch_executed",
                    "executed_task_ids": list(executed_ids),
                    "skipped_committed_ids": list(adapted.skipped_committed_ids),
                    "expired_deadline_ids": list(adapted.expired_deadline_ids),
                    "failed_task_ids": list(batch_result.failed_task_ids),
                    "total_committed": len(commit_store),
                },
            ],
        }
        if retrieval_branches:
            top_k = max(4, int(state.get("top_k") or 10), len(retrieval_branches) * 2)
            prev_seen = list(state.get("seen_chunks") or [])
            merged_docs, merged_seen, no_new_ev = merge_parallel_branch_results(
                retrieval_branches,
                top_k=top_k,
                guarantee_top_per_branch=True,
                previous_seen_chunks=prev_seen,
                round_index=int(state.get("retry_count") or 0),
                doc_path_by_branch=doc_path_by_branch,
            )
            merged_update["retrieved_docs"] = merged_docs
            merged_update["seen_chunks"] = merged_seen
            merged_update["no_new_evidence"] = bool(no_new_ev and prev_seen)
        if merged_units:
            existing_units = list(state.get("source_units") or [])
            for eu in existing_units:
                if isinstance(eu, dict):
                    uk = (eu.get("doc_id"), eu.get("page_no"), eu.get("id") or eu.get("text"))
                    if uk not in seen_unit_keys:
                        seen_unit_keys.add(uk)
                        merged_units.append(eu)
            merged_update["source_units"] = merged_units

        # Sync EvidenceStore atomically from committed updates
        doc_schema = dict(state.get("document_schema") or {}) if isinstance(state.get("document_schema"), Mapping) else {}
        doc_schema["evidence_store"] = EvidenceStore.from_state({**dict(state), **merged_update}).to_dict()
        merged_update["document_schema"] = doc_schema

        batch_result.executed_task_ids = executed_ids
        batch_result.merged_state_update = merged_update
        return batch_result

    def execute_tasks(
        self,
        agent_tasks: Iterable[AgentTask | Mapping[str, Any]],
        state: Mapping[str, Any],
        *,
        committed_commits: Mapping[str, Mapping[str, Any]] | None = None,
        external_task_statuses: Mapping[str, TaskStatus | str] | None = None,
        now_epoch: float | None = None,
        on_task_committed: Callable[[AgentTask, AgentResult, dict[str, Any]], None] | None = None,
    ) -> AgentExecutionBatchResult:
        """Synchronous wrapper around `execute_tasks_async`."""
        return run_coro_sync(
            self.execute_tasks_async(
                agent_tasks,
                state,
                committed_commits=committed_commits,
                external_task_statuses=external_task_statuses,
                now_epoch=now_epoch,
                on_task_committed=on_task_committed,
            )
        )
