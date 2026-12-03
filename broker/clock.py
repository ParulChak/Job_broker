"""Simulated clock + event queue.

Everything in the broker runs on *simulated* seconds. There are no real
sleeps anywhere, which is what lets a week-long trace replay in a second
and lets the live API run at, say, 120x wall-clock speed.

Two drivers use the same engine:
  - replay:  drain the heap as fast as possible (`run_until(inf)`)
  - api:     a background thread advances sim time proportionally to real
             time and asks the engine to process events up to that point.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

MINUTE = 60.0
HOUR = 3600.0


@dataclass(order=True)
class _Entry:
    at: float
    seq: int
    kind: str = field(compare=False)
    payload: Any = field(compare=False, default=None)


class SimClock:
    """A clock whose `now()` only ever moves when we say so.

    `speed` is only consulted by the API driver (see `wall_target`).
    speed=0 means "frozen, advance only on explicit command".
    """

    def __init__(self, start: float = 0.0, speed: float = 0.0) -> None:
        self._now = float(start)
        self.speed = float(speed)
        self._wall_anchor = time.monotonic()
        self._sim_anchor = float(start)

    def now(self) -> float:
        return self._now

    def set_now(self, t: float) -> None:
        if t < self._now:
            raise ValueError("simulated time cannot go backwards")
        self._now = float(t)

    def reanchor(self) -> None:
        """Pin the current sim time to the current wall time.

        Called on startup and whenever `speed` changes, so that a restart
        resumes simulated time exactly where it stopped (requirement 7)
        rather than jumping forward by however long the process was down.
        """
        self._wall_anchor = time.monotonic()
        self._sim_anchor = self._now

    def wall_target(self) -> float:
        """How far sim time *should* have advanced given the wall clock."""
        if self.speed <= 0:
            return self._now
        return self._sim_anchor + (time.monotonic() - self._wall_anchor) * self.speed


class EventQueue:
    """Min-heap of (time, kind, payload). Ties broken by insertion order."""

    def __init__(self) -> None:
        self._heap: list[_Entry] = []
        self._counter = itertools.count()
        self._cancelled: set[int] = set()

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, at: float, kind: str, payload: Any = None) -> int:
        seq = next(self._counter)
        heapq.heappush(self._heap, _Entry(at, seq, kind, payload))
        return seq

    def cancel(self, seq: int) -> None:
        self._cancelled.add(seq)

    def peek_time(self) -> float:
        while self._heap and self._heap[0].seq in self._cancelled:
            self._cancelled.discard(heapq.heappop(self._heap).seq)
        return self._heap[0].at if self._heap else math.inf

    def pop_due(self, until: float) -> _Entry | None:
        """Pop the earliest event at or before `until`, else None."""
        while self._heap:
            if self._heap[0].seq in self._cancelled:
                self._cancelled.discard(heapq.heappop(self._heap).seq)
                continue
            if self._heap[0].at > until:
                return None
            return heapq.heappop(self._heap)
        return None

    def drop_all(self) -> None:
        self._heap.clear()
        self._cancelled.clear()


def fmt(t: float) -> str:
    """Simulated seconds -> compact d/h/m string, for logs and the UI."""
    t = int(t)
    d, rem = divmod(t, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d{h:02d}h{m:02d}m"
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"
