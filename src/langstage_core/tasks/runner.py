"""TaskRunner: a single-process async worker pool for delegated agent tasks.

Generalizes the cron-scheduler pattern (an asyncio task driving the shared
``SessionAdapter``) into a durable, board-backed task queue:

- ``enqueue`` writes a ``queued`` row and returns a ``task_id`` immediately —
  the caller (an HTTP handler or an agent tool) never blocks on the run.
- ``concurrency`` worker coroutines each claim the oldest ``queued`` task
  (atomically, via the store), run it as its own ``SessionAdapter`` session,
  and transition it to ``done`` / ``failed`` / ``review_needed`` based on the
  session's typed ``outcome``.
- on ``start`` any ``ongoing`` rows left by a crash are requeued.

The runner depends only on the :class:`TaskStore` protocol and the public
``SessionAdapter`` surface, so a surface can back it with any store (in-memory,
SQLite, …) without touching this code.

Single-process by design: the worker count *is* the concurrency cap, and the
atomic claim is only atomic within one process — run one server worker.
"""
from __future__ import annotations

import asyncio
import functools
import contextvars
import logging
import uuid
from typing import Any, Optional

from .._text import TextJoiner
from ..resume import InvalidDecisionError, decision_problems
from .state import (
    CANCELLED,
    DONE,
    FAILED,
    ONGOING,
    QUEUED,
    REVIEW_NEEDED,
    TERMINAL_STATES,
    outcome_to_state,
)
from .store import Task, TaskStore, now_iso

logger = logging.getLogger(__name__)

#: Set to the running task's id while its agent executes, so delegation tools
#: called by that agent can record the spawned sub-task's ``parent_id``.
#: ``asyncio.create_task`` copies the context, so the value propagates into the
#: agent's run task and the tools it invokes.
current_task_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "langstage_current_task_id", default=None
)

#: Event ``type`` values that end a run's stream (the parser emits exactly one
#: per turn; an interrupt is followed by a trailing ``complete``).
_TERMINAL_EVENT_TYPES = frozenset({"complete", "error", "cancelled"})


def _one_answer_at_a_time(method: Any) -> Any:
    """Let one resume / follow-up / retry read and change a task's state at a time.

    Two answers to one approval at the same instant both read ``review_needed`` and were
    both accepted and logged, though only one ran. The second now returns ``False``.
    """

    @functools.wraps(method)
    async def wrapper(self: TaskRunner, *args: Any, **kwargs: Any) -> Any:
        async with self._answering:
            return await method(self, *args, **kwargs)

    return wrapper


class TaskRunner:
    """Runs delegated tasks on the app's asyncio loop. See module docstring."""

    def __init__(
        self,
        adapter: Any,
        store: TaskStore,
        *,
        concurrency: int = 3,
        thread_prefix: str = "task-",
        context_label: str = "Async task",
        poll_interval: float = 2.0,
    ) -> None:
        self._adapter = adapter
        self._store = store
        self._concurrency = max(1, concurrency)
        self._thread_prefix = thread_prefix
        self._context_label = context_label
        self._poll_interval = poll_interval
        self._workers: list[asyncio.Task] = []
        self._side_tasks: set[asyncio.Task] = set()  # resume runs, etc.
        self._wake = asyncio.Event()
        self._answering = asyncio.Lock()  # see _one_answer_at_a_time
        self._started = False

    @property
    def store(self) -> TaskStore:
        """The task store backing this runner (for read access from tools)."""
        return self._store

    # ── lifecycle ────────────────────────────────────────────────────
    async def start(self) -> None:
        """Set up the store, recover orphans, and spawn worker coroutines."""
        if self._started:
            return
        await self._store.setup()
        recovered = await self._store.requeue_orphans()
        if recovered:
            logger.info("TaskRunner requeued %d orphaned task(s) on startup", recovered)
        self._started = True
        self._workers = [
            asyncio.create_task(self._worker(i)) for i in range(self._concurrency)
        ]
        # Kick the workers in case there's already queued work.
        self._wake.set()

    async def shutdown(self) -> None:
        tasks = [*self._workers, *self._side_tasks]
        for t in tasks:
            t.cancel()
        # Await the cancellations so no tasks linger past shutdown (otherwise
        # the event loop can't close cleanly on the way down).
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._workers.clear()
        self._side_tasks.clear()
        self._started = False

    # ── public API ───────────────────────────────────────────────────
    async def enqueue(
        self,
        *,
        title: str,
        prompt: str,
        agent_spec: Optional[str] = None,
        parent_id: Optional[str] = None,
    ) -> str:
        """Create a queued task and return its id immediately (non-blocking)."""
        if not prompt or not prompt.strip():
            raise ValueError("Task prompt is required.")
        task_id = uuid.uuid4().hex
        task: Task = {
            "task_id": task_id,
            "parent_id": parent_id,
            "title": (title or prompt).strip()[:200],
            "prompt": prompt.strip(),
            "agent_spec": agent_spec,
            "state": QUEUED,
            "thread_id": f"{self._thread_prefix}{task_id}",
            "created_at": now_iso(),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "artifacts": None,
            "error": None,
            "interrupt": None,
        }
        await self._store.create(task)
        self._wake.set()
        return task_id

    async def cancel(self, task_id: str) -> bool:
        """Cancel a task. Stops the in-flight run if it's ``ongoing``."""
        task = await self._store.get(task_id)
        if task is None or task.get("state") in TERMINAL_STATES:
            return False
        # Mark cancelled first, then interrupt the in-flight run. The worker
        # awaiting that run sees the run task's CancelledError (its own
        # ``cancelling()`` is 0) and leaves the already-set state alone.
        await self._store.update(
            task_id, state=CANCELLED, finished_at=now_iso()
        )
        if task.get("state") == ONGOING:
            self._adapter.cancel(task["thread_id"])
        return True

    @_one_answer_at_a_time
    async def resume(
        self, task_id: str, decisions: list[dict[str, Any]] | dict[str, Any]
    ) -> bool:
        """Resume a ``review_needed`` task with HITL decisions (non-blocking).

        Flips the task back to ``ongoing`` and runs the resume in the
        background so the caller (an approve/reject HTTP handler) returns at
        once.

        ``decisions`` is the decision list (``[{"type": "approve"}]``). The
        ``{"decisions": [...]}`` envelope the streaming ``resume=`` takes is accepted
        too; it used to be double-wrapped into a garbage decision (gh #166). Anything
        else raises ``TypeError``.

        Decisions the pending HumanInTheLoopMiddleware request would refuse (a type
        that action doesn't allow, an ``edit`` without ``edited_action``, the wrong
        count) raise :class:`~langstage_core.resume.InvalidDecisionError` and leave
        the task in ``review_needed`` with its interrupt, so the approval can be
        answered again (gh #230). They used to fail the task and drop the interrupt.

        An accepted answer is appended to the task's event log as
        ``{"type": "resume", "decisions": [...]}`` before the run's own frames (gh #233).

        A task paused on several approvals at once (parallel branches) lists them all in
        ``task["interrupt"]["interrupts"]``, each with its ``interrupt_id``. Answer them with a map
        from id to decision list, ``{interrupt_id: [{"type": "approve"}], ...}``; a
        plain list is refused with :class:`~langstage_core.resume.InvalidDecisionError`
        naming the ids, and the task stays in ``review_needed`` (gh #278).
        """
        unwrap = lambda d: d["decisions"] if isinstance(d, dict) and isinstance(d.get("decisions"), list) else d  # noqa: E731
        keyed = isinstance(decisions, dict) and not isinstance(decisions.get("decisions"), list)
        decisions = {iid: unwrap(d) for iid, d in decisions.items()} if keyed else unwrap(decisions)
        lists = decisions.values() if keyed else [decisions]
        if not lists or not all(isinstance(d, list) for d in lists):
            raise TypeError(
                "decisions must be a list of decision dicts, e.g. [{'type': 'approve'}], "
                "or a map from interrupt id to such a list; "
                f"got {type(decisions).__name__}"
            )
        task = await self._store.get(task_id)
        if task is None or task.get("state") != REVIEW_NEEDED:
            return False
        pending = _pending_approvals(task.get("interrupt"))
        by_id = {i.get("interrupt_id"): i for i in pending if isinstance(i, dict)}
        if keyed:
            unknown = [iid for iid in decisions if iid not in by_id]
            if unknown:
                raise InvalidDecisionError(
                    f"no pending approval with id {', '.join(map(repr, unknown))} "
                    f"(pending: {', '.join(map(repr, by_id))}). Nothing was sent."
                )
            problems = [
                (f"{iid}: {p}" if len(pending) > 1 else p)
                for iid, d in decisions.items()
                for p in decision_problems({"decisions": d}, by_id[iid])
            ]
        elif len(pending) > 1:
            raise InvalidDecisionError(
                f"this task is waiting on {len(pending)} approvals "
                f"({', '.join(map(repr, by_id))}); answer each one by its interrupt id: "
                "{interrupt_id: [decisions], ...}. Nothing was sent."
            )
        else:
            problems = decision_problems({"decisions": decisions}, task.get("interrupt"))
        if problems:
            raise InvalidDecisionError(
                "; ".join(problems) + ". Nothing was sent; answer the approval again."
            )
        await self._store.update(
            task_id, state=ONGOING, interrupt=None, error=None, started_at=now_iso()
        )
        # Record the human's answer in the transcript before the run's frames, so a
        # replay shows what was decided, not only the agent's reply (gh #233).
        await self._store.append_events(task_id, [{"type": "resume", "decisions": decisions}])
        t = asyncio.create_task(self._resume_run(task, decisions))
        self._side_tasks.add(t)
        t.add_done_callback(self._side_tasks.discard)
        return True

    @_one_answer_at_a_time
    async def followup(self, task_id: str, message: str) -> bool:
        """Send a follow-up message to a finished task's thread (talk-back).

        Continues the conversation on the same thread (the checkpointer keeps
        history), runs in the background, and flips the task to ``ongoing`` →
        ``done`` with the new reply. For a ``review_needed`` task use
        :meth:`resume` instead. Non-blocking.

        The message is appended to the task's event log as
        ``{"type": "user", "role": "user", "content": ...}`` before the reply's frames
        (gh #233); the task's first turn stays in ``task["prompt"]``.
        """
        if not message or not message.strip():
            return False
        task = await self._store.get(task_id)
        if task is None or task.get("state") not in {DONE, FAILED, CANCELLED}:
            return False
        await self._store.update(
            task_id, state=ONGOING, finished_at=None, error=None, started_at=now_iso()
        )
        # The follow-up is a user turn: record it ahead of the reply it prompts, so a
        # replay of the transcript shows who said what (gh #233).
        await self._store.append_events(
            task_id, [{"type": "user", "role": "user", "content": message.strip()}]
        )
        t = asyncio.create_task(self._followup_run(task, message.strip()))
        self._side_tasks.add(t)
        t.add_done_callback(self._side_tasks.discard)
        return True

    async def _followup_run(self, task: Task, message: str) -> None:
        task_id = task["task_id"]
        token = current_task_id.set(task_id)
        try:
            session = self._adapter.submit_message(task["thread_id"], message)
        finally:
            current_task_id.reset(token)
        await self._await_run(task_id, session)

    @_one_answer_at_a_time
    async def retry(self, task_id: str) -> bool:
        """Re-queue a ``failed`` / ``cancelled`` task on the same thread.

        When the run stopped partway (it raised or was cancelled after the graph saved
        a checkpoint), the retry continues from that checkpoint: steps that already
        finished, and their side effects, don't run again, and the prompt isn't sent a
        second time (gh #249). A task cancelled while paused on an approval comes back
        to ``review_needed`` with the same approval. Only when nothing was checkpointed
        for the run (cancelled while still queued, or the checkpoint is gone, for
        example an in-memory saver after a restart) is the prompt sent again as a
        fresh turn."""
        task = await self._store.get(task_id)
        if task is None or task.get("state") not in {FAILED, CANCELLED}:
            return False
        await self._store.update(
            task_id,
            state=QUEUED,
            error=None,
            finished_at=None,
            started_at=None,
        )
        self._wake.set()
        return True

    # ── internals ────────────────────────────────────────────────────
    async def _worker(self, idx: int) -> None:
        while True:
            try:
                task = await self._store.claim_next()
            except Exception:  # pragma: no cover - defensive
                logger.exception("worker %d: claim_next failed", idx)
                task = None
            if task is None:
                # Nothing to do: sleep until woken or the poll timeout fires
                # (the timeout self-heals any missed wake signal). asyncio.timeout, not
                # wait_for: on Python 3.11 wait_for drops a cancel that lands as the wake
                # completes, and shutdown() then waits on this worker forever
                # (CPython gh-86296).
                try:
                    async with asyncio.timeout(self._poll_interval):
                        await self._wake.wait()
                except asyncio.TimeoutError:
                    pass
                self._wake.clear()
                continue
            await self._run_one(task)

    async def _run_one(self, task: Task) -> None:
        task_id = task["task_id"]
        # Tag the context so any sub-task the agent spawns records this as parent.
        # A retried or restart-recovered task whose run stopped partway continues
        # from its checkpoint instead of re-sending the prompt and starting over
        # (gh #249). A new task's thread has no checkpoint, so it starts fresh.
        resumable = await self._has_unfinished_run(task["thread_id"])
        current = await self._store.get(task_id)
        if current is not None and current.get("state") != ONGOING:
            return  # cancelled since it was claimed, with no run to stop yet
        token = current_task_id.set(task_id)
        try:
            if resumable:
                session = self._adapter.submit_continue(task["thread_id"])
            else:
                session = self._adapter.submit_message(
                    task["thread_id"],
                    task["prompt"],
                    context_parts=[f"[{self._context_label}: {task.get('title', task_id)}]"],
                )
        finally:
            current_task_id.reset(token)
        await self._await_run(task_id, session)

    async def _has_unfinished_run(self, thread_id: str) -> bool:
        """Whether ``thread_id`` stopped partway (an adapter without the check: no)."""
        check = getattr(self._adapter, "has_unfinished_run", None)
        if check is None or not hasattr(self._adapter, "submit_continue"):
            return False
        try:
            return bool(await check(thread_id))
        except Exception:  # pragma: no cover - the adapter's check is best-effort
            logger.exception("checking thread %s for an unfinished run failed", thread_id)
            return False

    async def _resume_run(
        self, task: Task, decisions: list[dict[str, Any]] | dict[str, Any]
    ) -> None:
        task_id = task["task_id"]
        token = current_task_id.set(task_id)
        try:
            session = self._adapter.submit_decisions(task["thread_id"], decisions)
        finally:
            current_task_id.reset(token)
        # The graph refuses what the stored interrupt didn't catch (it can differ from
        # the thread's, e.g. a store restored from elsewhere): put the approval back.
        await self._await_run(task_id, session, refused_restores=task.get("interrupt"))

    async def _await_run(
        self, task_id: str, session: Any, refused_restores: Any = None
    ) -> None:
        """Stream the run's events to the store as they arrive, then record the
        terminal outcome. Streaming (vs draining at the end) is what makes the
        per-task detail/replay view possible — including live-tailing."""
        text = TextJoiner()  # paragraph break at each message boundary (gh #200)
        q = getattr(session, "event_queue", None)
        run_task = getattr(session, "current_task", None)
        try:
            if q is not None:
                while True:
                    event = await q.get()
                    if event.get("type") == "progress":
                        # Only worth showing while it is current: a task's log is
                        # kept, and an agent can send thousands (gh #282).
                        continue
                    await self._store.append_events(task_id, [event])
                    if event.get("type") == "content" and event.get("role", "assistant") == "assistant":
                        text.add(event.get("content", ""), node=event.get("node"),
                                 message_id=event.get("message_id"))
                    if event.get("type") in _TERMINAL_EVENT_TYPES:
                        break
            if run_task is not None and not run_task.done():
                await run_task
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                # This worker is itself being cancelled (shutdown) → propagate
                # so it can exit; leave the task ``ongoing`` for restart recovery.
                raise
            # Otherwise the *run* task was cancelled via ``cancel()`` — its state
            # is already set; persist any stragglers and stop.
            await self._flush_remaining(task_id, q)
            return
        except Exception:  # pragma: no cover - _produce captures its own errors
            logger.exception("task %s run raised", task_id)

        result_text = text.text().strip() or None
        error = getattr(session, "error", None)
        if (
            refused_restores is not None
            and getattr(session, "outcome", None) == "error"
            and isinstance(error, str)
            and error.startswith(f"{InvalidDecisionError.__name__}:")
        ):
            await self._store.update(
                task_id, state=REVIEW_NEEDED, interrupt=refused_restores, error=error
            )
            return
        await self._record_outcome(task_id, session, result_text)

    async def _flush_remaining(self, task_id: str, q: Any) -> None:
        if q is None:
            return
        leftover: list[dict[str, Any]] = []
        while not q.empty():
            try:
                leftover.append(q.get_nowait())
            except asyncio.QueueEmpty:  # pragma: no cover
                break
        leftover = [e for e in leftover if e.get("type") != "progress"]
        if leftover:
            await self._store.append_events(task_id, leftover)

    async def _record_outcome(
        self, task_id: str, session: Any, result_text: Optional[str]
    ) -> None:
        outcome = getattr(session, "outcome", None)
        state = outcome_to_state(outcome)
        fields: dict[str, Any] = {"state": state}
        if state in TERMINAL_STATES:
            fields["finished_at"] = now_iso()
        if state == DONE:
            fields["result"] = result_text
        elif state == REVIEW_NEEDED:
            interrupt = getattr(session, "interrupt", None)
            pending = list(getattr(session, "interrupts", None) or [])
            if isinstance(interrupt, dict) and len(pending) > 1:
                # Several approvals at once (parallel branches): keep them all, inside
                # the existing field so every TaskStore can save it (gh #278).
                interrupt = {**interrupt, "interrupts": pending}
            fields["interrupt"] = interrupt
        elif state == FAILED:
            fields["error"] = getattr(session, "error", None) or "Task run failed."
        await self._store.update(task_id, **fields)


def _pending_approvals(interrupt: Any) -> list[dict[str, Any]]:
    """Every approval a ``review_needed`` task waits on: the ``interrupts`` list a
    task paused on several keeps inside ``task["interrupt"]`` (gh #278), else the one."""
    if not isinstance(interrupt, dict):
        return []
    many = interrupt.get("interrupts")
    return [i for i in many if isinstance(i, dict)] if isinstance(many, list) and many else [interrupt]


# ── process-global singleton (so agent tools can reach the runner) ──
_runner: Optional[TaskRunner] = None


def set_runner(runner: Optional[TaskRunner]) -> None:
    global _runner
    _runner = runner


def get_runner() -> Optional[TaskRunner]:
    return _runner
