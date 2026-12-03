"""Queue ordering policies (requirement 5: fairness).

The brief deliberately leaves fairness undefined, so here is the choice
and the reasoning.

THE PROBLEM WITH THE OBVIOUS ANSWER
Strict priority-then-FIFO is what everyone writes first. It has a known
failure: a team that submits a steady stream of `high` jobs starves every
other team indefinitely, and nothing in the system notices. Finance sees a
bill, ML engineers on the losing teams see jobs that never start, and the
platform team gets paged. That is the outcome we are trying to avoid.

THE POLICY WE SHIP: `fair_share`
Three ideas, in order of importance:

1. Priority still leads. Within the same moment, a `high` job outranks a
   `normal` one. High priority means "goes first in the queue"; it does NOT
   preempt a running job. Killing running work to satisfy a label destroys
   GPU-hours that have already been paid for, and the brief's own cost
   pressure argues against it. Documented, and easy to change.

2. Between teams at the same priority, the team that has used less of the
   cluster recently goes first. "Recently" is a 6-hour half-life on
   GPU-seconds, so a team that hammered the cluster overnight is not
   punished for it at noon the next day, but one that is hammering it right
   now yields. In-flight GPU-seconds count immediately, so a team cannot
   grab eight GPUs and keep its usage number low until they finish.

3. Aging beats starvation. A job's effective priority rises one rank per
   30 minutes of waiting, capped at +2. This is what guarantees a `low` job
   eventually runs even under a flood of `high` ones -- the fairness term
   alone does not, because a single team can submit everything.

Plus one admission rule: while other teams have work queued, a team may not
hold more than its equal share of cluster GPUs. The rule is work-conserving
-- if nobody else is waiting, the cap does not apply, so idle GPUs are never
held back for a team that has not asked for them.

THE ALTERNATIVE WE COMPARE AGAINST: `fifo_priority`
Strict priority, then submission order. No fairness term, no aging, no cap.
It is the honest baseline and it is what the trace replay is measured
against in ANALYSIS.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .clock import MINUTE
from .models import Job, Priority

USAGE_HALF_LIFE = 6 * 3600.0
AGING_INTERVAL = 30 * MINUTE
AGING_MAX_BOOST = 2


@dataclass
class TeamUsage:
    """Decayed GPU-seconds per team."""
    half_life: float = USAGE_HALF_LIFE
    _value: dict[str, float] = field(default_factory=dict)
    _last: dict[str, float] = field(default_factory=dict)

    def _decayed(self, team: str, now: float) -> float:
        v = self._value.get(team, 0.0)
        if v == 0.0:
            return 0.0
        dt = now - self._last.get(team, now)
        if dt <= 0:
            return v
        return v * math.pow(0.5, dt / self.half_life)

    def add(self, team: str, gpu_seconds: float, now: float) -> None:
        self._value[team] = self._decayed(team, now) + gpu_seconds
        self._last[team] = now

    def get(self, team: str, now: float) -> float:
        return self._decayed(team, now)

    def snapshot(self) -> dict:
        return {"value": self._value, "last": self._last}

    def restore(self, snap: dict) -> None:
        self._value = dict(snap.get("value", {}))
        self._last = dict(snap.get("last", {}))


def effective_rank(job: Job, now: float) -> int:
    """Priority rank plus an aging boost, so nothing starves."""
    waited = max(0.0, now - job.submitted_at)
    boost = min(AGING_MAX_BOOST, int(waited // AGING_INTERVAL))
    return job.priority.rank + boost


class Policy:
    name = "base"

    def order(self, queue: list[Job], now: float, usage: TeamUsage,
              inflight_gpu_seconds: dict[str, float]) -> list[Job]:
        raise NotImplementedError

    def team_cap_enabled(self) -> bool:
        return False


class FairSharePolicy(Policy):
    name = "fair_share"

    def order(self, queue, now, usage, inflight_gpu_seconds):
        def key(j: Job):
            recent = usage.get(j.team, now) + inflight_gpu_seconds.get(j.team, 0.0)
            return (-effective_rank(j, now), recent, j.submitted_at, j.id)
        return sorted(queue, key=key)

    def team_cap_enabled(self) -> bool:
        return True


class FifoPriorityPolicy(Policy):
    """The baseline: strict priority, then submission order."""
    name = "fifo_priority"

    def order(self, queue, now, usage, inflight_gpu_seconds):
        return sorted(queue, key=lambda j: (-j.priority.rank, j.submitted_at, j.id))

    def team_cap_enabled(self) -> bool:
        return False


POLICIES: dict[str, type[Policy]] = {
    FairSharePolicy.name: FairSharePolicy,
    FifoPriorityPolicy.name: FifoPriorityPolicy,
}


def make_policy(name: str) -> Policy:
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; have {sorted(POLICIES)}")
    return POLICIES[name]()
