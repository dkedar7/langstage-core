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
reading at the ``interrupt`` frame can answer straight away. A stream its reader left
mid-turn without closing (a ``break`` with the generator still referenced, as a notebook
does) can't end by itself, so after ``_PARKED_S`` unread it gives its place up to the next
turn: it is closed, and a reader that does come back gets an ``error`` frame (gh #285).

The scope is one process: turns are tracked per checkpointer object, and several workers
sharing a durable checkpointer can still overlap.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import threading
import time
import weakref
from collections import deque
from typing import Any, Callable

_POLL_S = 0.02
#: How long a resume lets a cancelled turn wind down before it counts as running.
_WIND_DOWN_S = 1.0
#: How long a frame can sit unread before a waiting turn may take the thread.
_PARKED_S = 5.0

# checkpointer -> thread_id -> the turns on that thread, the running one first. Plain
# deques polled from each waiter, not an asyncio.Lock: a Lock belongs to one event loop,
# and surfaces run turns on several (one per call, one per worker thread).
_TURNS: "weakref.WeakKeyDictionary[Any, dict[str, deque]]" = weakref.WeakKeyDictionary()
_TURNS_LOCK = threading.Lock()  # held only to add or remove a turn, never while waiting

# The turns this code is running inside of. A tool or node that starts a turn on its own
# thread would otherwise wait for itself forever.
_INSIDE: contextvars.ContextVar[tuple] = contextvars.ContextVar("langstage_turns", default=())


class _Turn:
    __slots__ = ("abandoned", "stream", "loop", "parked_since", "displaced")

    def __init__(self, stream: Any = None) -> None:
        self.abandoned = False
        self.stream = stream  # the frame generator, when a reader can leave it unread
        self.loop = asyncio.get_running_loop()
        self.parked_since: float | None = None  # when its last frame was handed out
        self.displaced = False


async def _close(stream: Any) -> None:
    try:
        await stream.aclose()
    except (Exception, asyncio.CancelledError):  # noqa: BLE001 - it is being thrown away
        pass


class TurnGate:
    """One turn's place on its thread. :meth:`enter` once, then :meth:`release`."""

    def __init__(self) -> None:
        self._turn: _Turn | None = None
        self._threads: dict[str, deque] | None = None
        self._thread_id = ""
        self.stream: Any = None
        self._entered: _Turn | None = None  # outlives release(), which _displace causes

    def park(self) -> None:
        """A frame is with the reader; the turn does nothing until it asks for the next."""
        if self._entered is not None:
            self._entered.parked_since = time.monotonic()

    def unpark(self) -> bool:
        """The reader is back. False if another turn took the thread meanwhile."""
        turn = self._entered
        if turn is None:
            return True
        with _TURNS_LOCK:
            turn.parked_since = None
            return not turn.displaced

    @staticmethod
    def _displace(turn: _Turn, queue: deque) -> "asyncio.Future | None":
        """Close a turn whose reader left it unread. Its own cleanup frees the thread."""
        with _TURNS_LOCK:
            since = turn.parked_since
            if turn.displaced or since is None or time.monotonic() - since < _PARKED_S:
                return None
            turn.displaced = turn.abandoned = True
            if not turn.loop.is_running():  # nothing can run its cleanup any more
                if turn in queue:
                    queue.remove(turn)
                return None
        if turn.loop is asyncio.get_running_loop():
            return asyncio.ensure_future(_close(turn.stream))
        asyncio.run_coroutine_threadsafe(_close(turn.stream), turn.loop)
        return None

    async def enter(self, agent: Any, thread_id: str, *, resuming: bool = False) -> None:
        """Take the thread, or raise ``NothingToResumeError`` for a resume that can't."""
        saver = getattr(getattr(agent, "graph", None), "checkpointer", None)
        if saver is None or isinstance(saver, bool):
            return  # nothing is kept between turns, so they can't collide
        turn = _Turn(self.stream)
        with _TURNS_LOCK:
            try:
                threads = _TURNS.setdefault(saver, {})
            except TypeError:  # a saver that can't be a weak key: no gate, as before
                return
            queue = threads.setdefault(thread_id, deque())
            ahead = list(queue)
            queue.append(turn)
        self._turn = self._entered = turn
        self._threads, self._thread_id = threads, thread_id
        try:
            deadline = time.monotonic() + _WIND_DOWN_S
            closing = None  # keeps the closing task referenced until it is done
            while queue[0] is not turn:
                if queue[0] in _INSIDE.get():
                    self.release()  # started from inside that turn: waiting would hang
                    return
                closing = self._displace(queue[0], queue) or closing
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


def one_turn(error_frame: Callable[[str], dict]) -> Callable:
    """Decorate a frame generator that takes a ``_gate``: notes when each frame is out with
    the reader, and ends the stream with ``error_frame(message)`` if another turn took the
    thread in the meantime (gh #285)."""

    def decorate(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def frames(*args: Any, **kwargs: Any):
            gate = TurnGate()
            stream = gate.stream = fn(*args, _gate=gate, **kwargs)
            try:
                async for frame in stream:
                    gate.park()
                    yield frame
                    if not gate.unpark():
                        yield error_frame(
                            "this stream was left unread for "
                            f"{_PARKED_S:g} s and another message took its thread, so the "
                            "turn was stopped. Close a stream you stop reading: "
                            "await frames.aclose()."
                        )
                        return
            finally:
                await stream.aclose()

        sig = inspect.signature(fn)
        frames.__signature__ = sig.replace(  # type: ignore[attr-defined]
            parameters=[p for p in sig.parameters.values() if p.name != "_gate"])
        return frames

    return decorate
