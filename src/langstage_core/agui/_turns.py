"""One turn at a time per conversation thread (gh #281).

LangGraph runs two overlapping turns on one thread side by side: a second Approve that
arrives while the first is still working finds the approval still pending in the
checkpoint and runs the approved step again, and two messages sent together lose one
from the history. Every wire enters a :class:`TurnGate` before it reads the thread.

- **A message** (or a continued run) waits for the turns ahead of it, in order.
- **A resume** never waits its turn: the approval it answers is the one being worked on,
  and running it later could answer a *different* approval its sender never saw. It is
  refused with :class:`~langstage_core.resume.NothingToResumeError`. The exception is a
  turn that is being cancelled: that one gets a moment to wind down.

A turn holds its place until it ends or pauses on an approval, so a consumer that stops
reading at the ``interrupt`` frame can answer straight away.

The scope is one process: turns are tracked per checkpointer object, and several workers
sharing a durable checkpointer can still overlap.
"""
from __future__ import annotations

import asyncio
import contextvars
import threading
import time
import weakref
from collections import deque
from typing import Any

_POLL_S = 0.02
#: How long a resume lets a cancelled turn wind down before it counts as running.
_WIND_DOWN_S = 1.0

# checkpointer -> thread_id -> the turns on that thread, the running one first. Plain
# deques polled from each waiter, not an asyncio.Lock: a Lock belongs to one event loop,
# and surfaces run turns on several (one per call, one per worker thread).
_TURNS: "weakref.WeakKeyDictionary[Any, dict[str, deque]]" = weakref.WeakKeyDictionary()
_TURNS_LOCK = threading.Lock()  # held only to add or remove a turn, never while waiting

# The turns this code is running inside of. A tool or node that starts a turn on its own
# thread would otherwise wait for itself forever.
_INSIDE: contextvars.ContextVar[tuple] = contextvars.ContextVar("langstage_turns", default=())


class _Turn:
    __slots__ = ("abandoned",)

    def __init__(self) -> None:
        self.abandoned = False


class TurnGate:
    """One turn's place on its thread. :meth:`enter` once, then :meth:`release`."""

    def __init__(self) -> None:
        self._turn: _Turn | None = None
        self._threads: dict[str, deque] | None = None
        self._thread_id = ""

    async def enter(self, agent: Any, thread_id: str, *, resuming: bool = False) -> None:
        """Take the thread, or raise ``NothingToResumeError`` for a resume that can't."""
        saver = getattr(getattr(agent, "graph", None), "checkpointer", None)
        if saver is None or isinstance(saver, bool):
            return  # nothing is kept between turns, so they can't collide
        turn = _Turn()
        with _TURNS_LOCK:
            try:
                threads = _TURNS.setdefault(saver, {})
            except TypeError:  # a saver that can't be a weak key: no gate, as before
                return
            queue = threads.setdefault(thread_id, deque())
            ahead = list(queue)
            queue.append(turn)
        self._turn, self._threads, self._thread_id = turn, threads, thread_id
        try:
            deadline = time.monotonic() + _WIND_DOWN_S
            while queue[0] is not turn:
                if queue[0] in _INSIDE.get():
                    self.release()  # started from inside that turn: waiting would hang
                    return
                if resuming and time.monotonic() > deadline:
                    break
                await asyncio.sleep(_POLL_S)
            if resuming and not all(t.abandoned for t in ahead):
                from ..resume import NothingToResumeError

                raise NothingToResumeError(
                    f"nothing to resume: a turn is already running on thread {thread_id!r} "
                    "(the approval may already have been answered). This answer was not sent."
                )
        except BaseException:
            self.release(abandoned=True)
            raise
        _INSIDE.set((*(t for t in _INSIDE.get() if t in queue), turn))

    def release(self, *, abandoned: bool = False) -> None:
        """Let the next turn in. ``abandoned``: this one was cancelled or closed early.
        Only the first call counts."""
        turn, threads = self._turn, self._threads
        if turn is None or threads is None:
            return
        self._turn = None
        turn.abandoned = abandoned
        with _TURNS_LOCK:
            queue = threads.get(self._thread_id)
            if queue is None or turn not in queue:  # pragma: no cover - defensive
                return
            queue.remove(turn)
            if not queue:
                del threads[self._thread_id]
