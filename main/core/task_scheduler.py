"""Bounded asynchronous execution of a validated research DAG."""

import asyncio
import contextvars
import math
import socket
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import Event, Lock
from types import MappingProxyType
from typing import Any

from core.research_tasks import DependencyStatus, ResearchPlan, ResearchTask, TaskStatus


@dataclass(frozen=True)
class HttpClientConfig:
    """
    Canonical HTTP client configuration shared between `UnifiedLLMClient` and per-attempt
    pooled `httpx.Client` instances created inside `_AttemptControl.get_or_create_http_client()`.
    """

    timeout: Any = 120.0
    headers: Mapping[str, str] | None = None
    follow_redirects: bool = False
    auth: Any = None
    base_url: str | None = None
    event_hooks: Mapping[str, list[Callable[..., Any]]] | None = None
    cookies: Any = None
    params: Any = None
    trust_env: bool = True
    verify: Any = True
    cert: Any = None
    proxy: Any = None
    limits: Any = None
    mounts: Mapping[str, Any] | None = None

    def to_client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "follow_redirects": bool(self.follow_redirects),
            "trust_env": bool(self.trust_env),
            "verify": self.verify,
        }
        if self.headers is not None:
            kwargs["headers"] = dict(self.headers)
        if self.auth is not None:
            kwargs["auth"] = self.auth
        if self.base_url:
            kwargs["base_url"] = str(self.base_url)
        if isinstance(self.event_hooks, Mapping) and any(self.event_hooks.values()):
            kwargs["event_hooks"] = {k: list(v) for k, v in self.event_hooks.items()}
        if self.cookies is not None:
            kwargs["cookies"] = dict(self.cookies) if isinstance(self.cookies, Mapping) else self.cookies
        if self.params is not None:
            kwargs["params"] = dict(self.params) if isinstance(self.params, Mapping) else self.params
        if self.cert is not None:
            kwargs["cert"] = self.cert
        if self.proxy is not None:
            kwargs["proxy"] = self.proxy
        if self.limits is not None:
            kwargs["limits"] = self.limits
        if isinstance(self.mounts, Mapping) and self.mounts:
            kwargs["mounts"] = dict(self.mounts)
        return kwargs

    @classmethod
    def from_client(cls, base_client: Any) -> "HttpClientConfig":
        """Build an `HttpClientConfig` from an attached config or by inspecting an existing `httpx.Client`."""
        attached = getattr(base_client, "_http_client_config", None)
        if isinstance(attached, cls):
            return attached
        headers = dict(base_client.headers) if getattr(base_client, "headers", None) else None
        raw_base_url = getattr(base_client, "base_url", None)
        base_url = str(raw_base_url) if raw_base_url and str(raw_base_url) else None
        raw_hooks = getattr(base_client, "event_hooks", None)
        event_hooks = (
            {k: list(v) for k, v in raw_hooks.items()}
            if isinstance(raw_hooks, Mapping) and any(raw_hooks.values())
            else None
        )
        raw_cookies = getattr(base_client, "cookies", None)
        cookies = dict(raw_cookies) if raw_cookies else None
        raw_params = getattr(base_client, "params", None)
        params = dict(raw_params) if raw_params else None
        trust_env = bool(getattr(base_client, "_trust_env", True))

        limits = None
        try:
            import httpx

            pool = getattr(getattr(base_client, "_transport", None), "_pool", None)
            if pool is not None:
                max_conn = getattr(pool, "_max_connections", None)
                max_ka = getattr(pool, "_max_keepalive_connections", None)
                ka_exp = getattr(pool, "_keepalive_expiry", None)
                if max_conn is not None or max_ka is not None or ka_exp is not None:
                    limits = httpx.Limits(
                        max_connections=max_conn,
                        max_keepalive_connections=max_ka,
                        keepalive_expiry=ka_exp,
                    )
        except Exception:
            limits = None

        return cls(
            timeout=getattr(base_client, "timeout", 120.0),
            headers=headers,
            follow_redirects=bool(getattr(base_client, "follow_redirects", False)),
            auth=getattr(base_client, "auth", None),
            base_url=base_url,
            event_hooks=event_hooks,
            cookies=cookies,
            params=params,
            trust_env=trust_env,
            limits=limits,
        )


def build_http_client(config: HttpClientConfig) -> Any:
    """Create an `httpx.Client` from `HttpClientConfig` and attach the canonical config for per-attempt cloning."""
    import httpx

    client = httpx.Client(**config.to_client_kwargs())
    client._http_client_config = config  # type: ignore[attr-defined]
    return client


class _AttemptControl:
    """Thread-safe cancellation signal, monotonic deadline, cancel hooks, and worker-thread trackers."""

    def __init__(
        self,
        *,
        deadline_monotonic: float | None = None,
        parent: "_AttemptControl | None" = None,
    ) -> None:
        self.cancel_event = Event()
        self.deadline_monotonic = deadline_monotonic
        self._lock = Lock()
        self._hooks: dict[int, Callable[[], None]] = {}
        self._next_hook_id = 0
        self._worker_done_events: list[Event] = []
        self._pooled_clients: dict[int, Any] = {}
        self._closed = False
        self._parent_unregister: Callable[[], None] | None = None

        if parent is not None:
            if parent.deadline_monotonic is not None:
                if self.deadline_monotonic is None or parent.deadline_monotonic < self.deadline_monotonic:
                    self.deadline_monotonic = parent.deadline_monotonic
            if parent.cancel_event.is_set():
                self.cancel_event.set()
            else:
                self._parent_unregister = parent.register_hook(self.cancel)

    def cancel(self) -> None:
        with self._lock:
            self.cancel_event.set()
            hooks = list(self._hooks.values())
            self._hooks.clear()
            clients = list(self._pooled_clients.values())
            self._pooled_clients.clear()
        for client in clients:
            _abort_httpx_client_sockets(client)
        for callback in hooks:
            try:
                callback()
            except Exception:
                pass

    def close(self) -> None:
        """Close all per-attempt pooled HTTP clients cleanly when the attempt finishes."""
        with self._lock:
            self._closed = True
            clients = list(self._pooled_clients.values())
            self._pooled_clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass

    def get_or_create_http_client(
        self,
        base_client: Any,
        *,
        config: HttpClientConfig | None = None,
    ) -> Any:
        """
        Return a per-attempt pooled `httpx.Client` created from the canonical `HttpClientConfig`
        so repeated HTTP calls within the same task attempt reuse TCP/TLS keep-alive connections
        while remaining cleanly cancellable without closing any shared singleton client.
        """
        key = id(base_client)
        with self._lock:
            if self.cancel_event.is_set() or self._closed:
                raise TaskCancelledError("Scheduled task cooperatively cancelled before HTTP client dispatch.")
            existing = self._pooled_clients.get(key)
            if existing is not None and not getattr(existing, "is_closed", False):
                return existing
            resolved_cfg = config if isinstance(config, HttpClientConfig) else HttpClientConfig.from_client(base_client)
            pooled = build_http_client(resolved_cfg)
            self._pooled_clients[key] = pooled
            return pooled

    def detach_parent(self) -> None:
        unreg = self._parent_unregister
        self._parent_unregister = None
        if unreg is not None:
            try:
                unreg()
            except Exception:
                pass

    def register_hook(self, callback: Callable[[], None]) -> Callable[[], None]:
        fire_now = False
        hook_id = -1
        with self._lock:
            if self.cancel_event.is_set():
                fire_now = True
            else:
                self._next_hook_id += 1
                hook_id = self._next_hook_id
                self._hooks[hook_id] = callback
        if fire_now:
            try:
                callback()
            except Exception:
                pass
            return lambda: None

        def _unregister() -> None:
            with self._lock:
                self._hooks.pop(hook_id, None)

        return _unregister

    def track_worker(self) -> Event:
        done = Event()
        with self._lock:
            self._worker_done_events.append(done)
        return done

    def has_active_workers(self) -> bool:
        with self._lock:
            return any(not ev.is_set() for ev in self._worker_done_events)

    def wait_for_workers(self, timeout_seconds: float) -> bool:
        with self._lock:
            events = list(self._worker_done_events)
        if not events:
            return True
        end_at = time.monotonic() + max(0.0, float(timeout_seconds))
        for ev in events:
            rem = end_at - time.monotonic()
            if rem <= 0:
                return all(e.is_set() for e in events)
            if not ev.wait(timeout=rem):
                return False
        return True


_CURRENT_CANCEL_EVENT: contextvars.ContextVar[Event | None] = contextvars.ContextVar(
    "task_scheduler_cancel_event",
    default=None,
)
_CURRENT_ATTEMPT_CONTROL: contextvars.ContextVar[_AttemptControl | None] = contextvars.ContextVar(
    "task_scheduler_attempt_control",
    default=None,
)


def get_current_cancel_event() -> Event | None:
    """Return the cooperative cancellation `threading.Event` for the active scheduled attempt, if any."""
    control = _CURRENT_ATTEMPT_CONTROL.get()
    if control is not None:
        return control.cancel_event
    return _CURRENT_CANCEL_EVENT.get()


def get_current_task_deadline() -> float | None:
    """Return the monotonic deadline timestamp for the active scheduled attempt (bounded by run timeout), if any."""
    control = _CURRENT_ATTEMPT_CONTROL.get()
    return control.deadline_monotonic if control is not None else None


def get_remaining_task_timeout() -> float | None:
    """Return remaining seconds before the active scheduled task deadline, or None if unscheduled."""
    deadline = get_current_task_deadline()
    if deadline is None:
        return None
    return deadline - time.monotonic()


def register_cancel_hook(callback: Callable[[], None]) -> Callable[[], None]:
    """
    Register a thread-safe callback fired immediately if/when the active scheduled attempt is cancelled.
    Returns an idempotent unregister callable.
    """
    control = _CURRENT_ATTEMPT_CONTROL.get()
    if control is None:
        ev = _CURRENT_CANCEL_EVENT.get()
        if ev is not None and ev.is_set():
            try:
                callback()
            except Exception:
                pass
        return lambda: None
    return control.register_hook(callback)


class TaskCancelledError(RuntimeError):
    """Cooperative cancellation triggered inside a scheduled worker thread."""


def is_task_cancelled() -> bool:
    """Return True when the active scheduled attempt has timed out or been cancelled."""
    ev = get_current_cancel_event()
    return bool(ev is not None and ev.is_set())


def raise_if_task_cancelled(stage: str = "") -> None:
    """Abort the active scheduled worker promptly when its cooperative cancel event is set."""
    if is_task_cancelled():
        suffix = f" at stage '{stage}'" if stage else ""
        raise TaskCancelledError(f"Scheduled task cooperatively cancelled{suffix}.")


def effective_http_timeout(default_timeout: float, *, min_timeout: float = 0.01) -> float:
    """
    Clamp an outbound HTTP timeout to the remaining `TaskScheduler` deadline so blocking requests
    never outlive the active attempt or schedule timeout.
    """
    raise_if_task_cancelled("http_timeout_check")
    base = max(float(min_timeout), float(default_timeout))
    remaining = get_remaining_task_timeout()
    if remaining is None:
        return base
    if remaining <= 0:
        raise TaskCancelledError("Scheduled task deadline exhausted before HTTP request.")
    return max(float(min_timeout), min(base, remaining))


def _abort_httpx_client_sockets(client: Any) -> None:
    """Best-effort immediate socket shutdown + close for an in-flight scoped `httpx.Client`."""
    try:
        pool = getattr(getattr(client, "_transport", None), "_pool", None)
        for conn in list(getattr(pool, "_connections", ()) or ()):
            for holder in (conn, getattr(conn, "_connection", None)):
                ns = getattr(holder, "_network_stream", None)
                sock = getattr(ns, "_sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
    except Exception:
        pass
    try:
        client.close()
    except Exception:
        pass


def make_cancellable_post(
    client: Any,
    *,
    client_config: HttpClientConfig | None = None,
) -> Callable[..., Any]:
    """
    Wrap `client.post` so requests running inside a `TaskScheduler` attempt:
      1. Clamp `timeout` to the remaining task/schedule deadline (`effective_http_timeout`).
      2. Reuse one per-attempt pooled `httpx.Client` created from `HttpClientConfig` (preserving
         TCP/TLS keep-alive pooling across multi-batch requests inside the same attempt) that is
         aborted & closed on cancellation without ever closing a shared singleton `client`.
      3. Preserve custom `httpx.MockTransport` and monkeypatched `client.post` callables.
    """
    def _post(url: str, **kwargs: Any) -> Any:
        control = _CURRENT_ATTEMPT_CONTROL.get()
        if control is None:
            return client.post(url, **kwargs)
        raise_if_task_cancelled("http_pre_request")
        req_kwargs = dict(kwargs)
        raw_timeout = req_kwargs.get("timeout")
        if isinstance(raw_timeout, (int, float)):
            req_kwargs["timeout"] = effective_http_timeout(float(raw_timeout))
        elif raw_timeout is None:
            rem = get_remaining_task_timeout()
            if rem is not None:
                if rem <= 0:
                    raise TaskCancelledError("Scheduled task deadline exhausted before HTTP request.")
                req_kwargs["timeout"] = max(0.01, rem)

        use_attempt_pool = False
        try:
            import httpx
            use_attempt_pool = (
                isinstance(client, httpx.Client)
                and type(getattr(client, "_transport", None)) is httpx.HTTPTransport
                and "post" not in getattr(client, "__dict__", {})
            )
        except Exception:
            use_attempt_pool = False

        if not use_attempt_pool:
            try:
                resp = client.post(url, **req_kwargs)
            except Exception:
                raise_if_task_cancelled("http_post_error")
                raise
            raise_if_task_cancelled("http_post_response")
            return resp

        pooled = control.get_or_create_http_client(client, config=client_config)
        try:
            raise_if_task_cancelled("http_pre_send")
            resp = pooled.post(url, **req_kwargs)
        except Exception:
            raise_if_task_cancelled("http_aborted_in_flight")
            raise
        raise_if_task_cancelled("http_post_response")
        return resp

    return _post


def cancellable_get(
    url: str,
    *,
    timeout: float = 5.0,
    headers: dict[str, str] | None = None,
    client: Any | None = None,
    **kwargs: Any,
) -> Any:
    """
    Execute an HTTP GET request that respects the active `TaskScheduler` deadline and cooperative
    cancellation control (`_AttemptControl`):
      - Outside a scheduled task, falls back cleanly to `client.get(...)` or `httpx.get(...)`.
      - Inside a scheduled attempt, clamps `timeout` via `effective_http_timeout()` and aborts
        the underlying TCP socket immediately on cancellation without touching any shared client.
      - Always re-raises `TaskCancelledError` when cancelled.
    """
    import httpx

    control = _CURRENT_ATTEMPT_CONTROL.get()
    req_kwargs: dict[str, Any] = dict(kwargs)
    if headers is not None:
        req_kwargs["headers"] = headers

    if control is None:
        if client is not None:
            return client.get(url, timeout=timeout, **req_kwargs)
        return httpx.get(url, timeout=timeout, **req_kwargs)

    raise_if_task_cancelled("http_get_pre_request")
    if isinstance(timeout, (int, float)):
        req_timeout: Any = effective_http_timeout(float(timeout))
    else:
        rem = get_remaining_task_timeout()
        if rem is not None:
            if rem <= 0:
                raise TaskCancelledError("Scheduled task deadline exhausted before HTTP GET request.")
            req_timeout = max(0.01, rem)
        else:
            req_timeout = timeout

    if client is not None:
        use_attempt_pool = (
            isinstance(client, httpx.Client)
            and type(getattr(client, "_transport", None)) is httpx.HTTPTransport
            and "get" not in getattr(client, "__dict__", {})
        )
        if not use_attempt_pool:
            try:
                resp = client.get(url, timeout=req_timeout, **req_kwargs)
            except Exception:
                raise_if_task_cancelled("http_get_error")
                raise
            raise_if_task_cancelled("http_get_response")
            return resp
        pooled = control.get_or_create_http_client(client)
        try:
            raise_if_task_cancelled("http_get_pre_send")
            resp = pooled.get(url, timeout=req_timeout, **req_kwargs)
        except Exception:
            raise_if_task_cancelled("http_get_aborted_in_flight")
            raise
        raise_if_task_cancelled("http_get_response")
        return resp

    scoped = httpx.Client(timeout=req_timeout)
    unregister = control.register_hook(lambda: _abort_httpx_client_sockets(scoped))
    try:
        raise_if_task_cancelled("http_get_pre_send")
        resp = scoped.get(url, timeout=req_timeout, **req_kwargs)
    except Exception:
        raise_if_task_cancelled("http_get_aborted_in_flight")
        raise
    finally:
        unregister()
        try:
            scoped.close()
        except Exception:
            pass
    raise_if_task_cancelled("http_get_response")
    return resp


async def run_in_thread_cancellable(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """
    Execute a synchronous callable inside a worker thread while propagating the active
    `TaskScheduler` cooperative cancellation control/deadline, tracking worker completion
    to prevent overlapping retries, and short-circuiting if already cancelled.
    """
    control = _CURRENT_ATTEMPT_CONTROL.get()
    cancel_event = control.cancel_event if control is not None else _CURRENT_CANCEL_EVENT.get()
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Task cancelled before worker thread dispatch.")
    done_event = control.track_worker() if control is not None else None

    def _invoke() -> Any:
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Task cancelled before worker execution.")
            return func(*args, **kwargs)
        finally:
            if done_event is not None:
                done_event.set()

    return await asyncio.to_thread(_invoke)


class TaskTimeoutError(TimeoutError):
    """One executor attempt exceeded its time limit."""


class ScheduleTimeoutError(TimeoutError):
    """The schedule exhausted its overall time limit."""


def _seconds(value: float, name: str, *, allow_zero: bool = False) -> float:
    try:
        seconds = float(value) if type(value) in {int, float} else math.nan
    except OverflowError:
        seconds = math.inf
    if not math.isfinite(seconds) or seconds < 0 or (seconds == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number.")
    return seconds


@dataclass(frozen=True)
class TaskPolicy:
    """Limit each attempt and retry only configured exceptions after it has finished."""

    timeout_seconds: float | None = None
    max_retries: int = 0
    retry_delay_seconds: float = 0
    retry_on: tuple[type[Exception], ...] = (TimeoutError,)

    def __post_init__(self):
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer.")
        if self.timeout_seconds is not None:
            timeout = _seconds(self.timeout_seconds, "timeout_seconds")
            object.__setattr__(self, "timeout_seconds", timeout)
        delay = _seconds(self.retry_delay_seconds, "retry_delay_seconds", allow_zero=True)
        object.__setattr__(self, "retry_delay_seconds", delay)
        if not isinstance(self.retry_on, Iterable):
            raise ValueError("retry_on must contain Exception classes.")
        retry_on = tuple(self.retry_on)
        if any(not isinstance(error, type) or not issubclass(error, Exception) for error in retry_on):
            raise ValueError("retry_on must contain Exception classes.")
        object.__setattr__(self, "retry_on", retry_on)


@dataclass(frozen=True)
class TaskOutcome:
    status: TaskStatus
    output: Any = None
    error: Exception | None = None
    blocked_by: tuple[str, ...] = ()
    attempts: int = 0


TaskExecutor = Callable[[ResearchTask, Mapping[str, TaskOutcome]], Awaitable[Any]]


async def _execute(
    executor: TaskExecutor, task: ResearchTask, dependencies: Mapping[str, TaskOutcome],
    policy: TaskPolicy, attempt_counts: dict[str, int],
    *,
    run_deadline_monotonic: float | None = None,
    schedule_control: _AttemptControl | None = None,
) -> TaskOutcome:
    execution = asyncio.current_task()
    clock = asyncio.get_running_loop().time
    attempt = 0
    while True:
        attempt += 1
        attempt_counts[task.id] = attempt
        deadline = asyncio.timeout(policy.timeout_seconds)
        now_mono = time.monotonic()
        attempt_dl = (now_mono + policy.timeout_seconds) if policy.timeout_seconds is not None else None
        if attempt_dl is not None and run_deadline_monotonic is not None:
            effective_dl: float | None = min(attempt_dl, run_deadline_monotonic)
        else:
            effective_dl = attempt_dl if attempt_dl is not None else run_deadline_monotonic

        control = _AttemptControl(deadline_monotonic=effective_dl, parent=schedule_control)
        control_token = _CURRENT_ATTEMPT_CONTROL.set(control)
        cancel_token = _CURRENT_CANCEL_EVENT.set(control.cancel_event)
        error = None
        output = None
        try:
            try:
                async with deadline:
                    output = await executor(task, dependencies)
            except Exception as exc:
                control.cancel()
                error = exc
            except BaseException:
                control.cancel()
                raise
            finally:
                expires_at = deadline.when()
                if deadline.expired() or (expires_at is not None and clock() >= expires_at):
                    control.cancel()
        finally:
            control.close()
            control.detach_parent()
            _CURRENT_CANCEL_EVENT.reset(cancel_token)
            _CURRENT_ATTEMPT_CONTROL.reset(control_token)
        if execution is not None and execution.cancelling():
            raise asyncio.CancelledError
        expires_at = deadline.when()
        if deadline.expired() or (expires_at is not None and clock() >= expires_at):
            error = TaskTimeoutError(f"Task {task.id!r} attempt {attempt} timed out.")
        if error is None:
            return TaskOutcome(TaskStatus.COMPLETED, output=output, attempts=attempt)
        if attempt > policy.max_retries or not isinstance(error, policy.retry_on):
            return TaskOutcome(TaskStatus.FAILED, error=error, attempts=attempt)

        # Never start an overlapping retry while a worker thread from the previous attempt is still active.
        drain_elapsed = 0.0
        if control.has_active_workers():
            drain_budget = min(max(policy.retry_delay_seconds, 0.25), 1.5)
            if run_deadline_monotonic is not None:
                rem_run = run_deadline_monotonic - time.monotonic()
                if rem_run <= 0:
                    return TaskOutcome(TaskStatus.FAILED, error=error, attempts=attempt)
                drain_budget = min(drain_budget, max(0.05, rem_run))
            drain_t0 = time.monotonic()
            drained = await asyncio.to_thread(control.wait_for_workers, drain_budget)
            drain_elapsed = time.monotonic() - drain_t0
            if not drained:
                return TaskOutcome(
                    TaskStatus.FAILED,
                    error=TaskTimeoutError(
                        f"Task {task.id!r} attempt {attempt} timed out and previous worker thread is still active; "
                        "refusing overlapping retry."
                    ),
                    attempts=attempt,
                )

        remaining_delay = policy.retry_delay_seconds - drain_elapsed
        if remaining_delay > 0:
            await asyncio.sleep(remaining_delay)


class TaskScheduler:
    """Own the task state for one plan and pass dependency outcomes to its executor."""

    def __init__(
        self, tasks: Iterable[ResearchTask], *, max_concurrency: int,
        task_policies: Mapping[str, TaskPolicy] | None = None,
        run_timeout_seconds: float | None = None,
    ):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer.")
        self._plan = ResearchPlan(tasks)
        self._max_concurrency = max_concurrency
        self._default_policy = TaskPolicy()
        self._task_policies = dict(task_policies or {})
        self._run_timeout = (
            None if run_timeout_seconds is None else _seconds(run_timeout_seconds, "run_timeout_seconds")
        )
        self._run_lock = Lock()
        self._outcomes: dict[str, TaskOutcome] = {}
        snapshot = self._plan.tasks
        for task_id, policy in self._task_policies.items():
            if task_id not in snapshot:
                raise ValueError(f"Execution policy names unknown task {task_id!r}.")
            if not isinstance(policy, TaskPolicy):
                raise ValueError(f"Execution policy for task {task_id!r} must be a TaskPolicy.")
        for task in snapshot.values():
            if task.status == TaskStatus.RUNNING:
                raise ValueError(f"Task {task.id!r} is already running.")
            if task.status.is_terminal:
                self._outcomes[task.id] = TaskOutcome(task.status)

    @property
    def tasks(self) -> Mapping[str, ResearchTask]:
        return self._plan.tasks

    def _record(self, task_id: str, outcome: TaskOutcome) -> None:
        self._plan.transition(task_id, outcome.status)
        self._outcomes[task_id] = outcome

    async def run(self, executor: TaskExecutor) -> dict[str, TaskOutcome]:
        """Run pending work and return outcomes in plan order, retaining prior results."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("The scheduler is already running.")
        attempt_counts: dict[str, int] = {}
        deadline = asyncio.timeout(self._run_timeout)
        run_deadline_mono = (time.monotonic() + self._run_timeout) if self._run_timeout is not None else None
        schedule_control = _AttemptControl(
            deadline_monotonic=run_deadline_mono,
            parent=_CURRENT_ATTEMPT_CONTROL.get(),
        )
        try:
            pending = {task.id: task for task in self.tasks.values() if task.status == TaskStatus.PENDING}
            active: dict[asyncio.Task[TaskOutcome], str] = {}
            async with deadline, asyncio.TaskGroup() as group:
                while pending or active:
                    skipped = False
                    for task_id, task in tuple(pending.items()):
                        check = self._plan.check_dependencies(task_id)
                        if check.status == DependencyStatus.BLOCKED:
                            self._record(task_id, TaskOutcome(TaskStatus.SKIPPED, blocked_by=check.blocked_by))
                            del pending[task_id]
                            skipped = True
                        elif check.status == DependencyStatus.READY and len(active) < self._max_concurrency:
                            dependencies = MappingProxyType({key: self._outcomes[key] for key in task.dependencies})
                            running = self._plan.transition(task_id, TaskStatus.RUNNING)
                            policy = self._task_policies.get(task_id, self._default_policy)
                            future = group.create_task(
                                _execute(
                                    executor,
                                    running,
                                    dependencies,
                                    policy,
                                    attempt_counts,
                                    run_deadline_monotonic=run_deadline_mono,
                                    schedule_control=schedule_control,
                                )
                            )
                            active[future] = task_id
                            del pending[task_id]

                    # Skips can unlock cleanup or block an earlier task in plan order.
                    if skipped:
                        continue
                    if not active:
                        if pending:
                            raise RuntimeError("The research plan has pending tasks with no way to progress.")
                        break
                    done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                    for future in done:
                        task_id = active.pop(future)
                        outcome = (
                            TaskOutcome(TaskStatus.CANCELLED, attempts=attempt_counts.get(task_id, 0))
                            if future.cancelled() else future.result()
                        )
                        self._record(task_id, outcome)
            return {task_id: self._outcomes[task_id] for task_id in self.tasks}
        except TimeoutError as exc:
            schedule_control.cancel()
            if deadline.expired():
                raise ScheduleTimeoutError("Research schedule timed out.") from exc
            raise
        except BaseException:
            schedule_control.cancel()
            raise
        finally:
            # TaskGroup awaits coroutine cancellation, while Python worker threads launched via
            # asyncio.to_thread cannot be forcibly killed and exit cooperatively via schedule_control
            # (cancel_event + deadline-clamped socket timeouts + registered socket-abort hooks).
            schedule_control.cancel()
            schedule_control.close()
            schedule_control.detach_parent()
            try:
                for task in self.tasks.values():
                    if not task.status.is_terminal:
                        self._record(
                            task.id, TaskOutcome(TaskStatus.CANCELLED, attempts=attempt_counts.get(task.id, 0)),
                        )
            finally:
                self._run_lock.release()
