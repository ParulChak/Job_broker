"""Domain types. Deliberately plain: dataclasses + enums, no ORM."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"

    @property
    def rank(self) -> int:
        # Higher is better. Used as the first key in every queue ordering.
        return {"low": 0, "normal": 1, "high": 2}[self.value]


class NodeState(str, Enum):
    LAUNCHING = "launching"      # paid for, not usable yet
    READY = "ready"              # can host jobs
    DRAINING = "draining"        # interruption notice received; no new jobs
    TERMINATED = "terminated"    # given back, billing stopped
    FAILED = "failed"            # never became ready; still billed until given up


# --- Provider catalogue -------------------------------------------------
# Price is per node-hour for the on-demand variant. Interruptible nodes
# cost 35% of this (see provider.py). Numbers are invented for the
# exercise but keep the usual shape: bigger node, slightly better $/GPU.
NODE_TYPES: dict[str, dict] = {
    "g1": {"gpus": 1, "price_per_hour": 3.00},
    "g4": {"gpus": 4, "price_per_hour": 11.20},
    "g8": {"gpus": 8, "price_per_hour": 21.60},
}

VALID_GPU_REQUESTS = (1, 2, 4, 8)


def smallest_type_for(gpus: int) -> str | None:
    """Cheapest node type with at least `gpus` GPUs."""
    for name in ("g1", "g4", "g8"):
        if NODE_TYPES[name]["gpus"] >= gpus:
            return name
    return None


@dataclass
class Job:
    id: str
    idempotency_key: str
    team: str
    gpus: int
    est_minutes: float
    priority: Priority
    state: JobState = JobState.QUEUED
    submitted_at: float = 0.0
    started_at: float | None = None
    ended_at: float | None = None
    node_id: str | None = None
    # What the simulator will actually do with this job. The scheduler is
    # never allowed to read this -- it only knows est_minutes.
    actual_minutes: float | None = None
    outcome: str = "succeeded"   # what the sim ends it as, if not cancelled
    restarts: int = 0            # times requeued after a spot interruption
    note: str = ""

    @property
    def wait_seconds(self) -> float | None:
        if self.started_at is None:
            return None
        return self.started_at - self.submitted_at

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "idempotency_key": self.idempotency_key,
            "team": self.team,
            "gpus": self.gpus,
            "est_minutes": self.est_minutes,
            "priority": self.priority.value,
            "state": self.state.value,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "node_id": self.node_id,
            "wait_seconds": self.wait_seconds,
            "restarts": self.restarts,
            "note": self.note,
        }


@dataclass
class Node:
    id: str
    type: str
    interruptible: bool
    state: NodeState
    launched_at: float
    ready_at: float | None = None
    terminated_at: float | None = None
    # Security: once a job from team X lands here, no other team may share
    # the node while that job runs. `tenant` is cleared when the node empties.
    tenant: str | None = None
    running_job_ids: list[str] = field(default_factory=list)
    idle_since: float | None = None
    interrupt_at: float | None = None   # when the provider will take it back

    @property
    def gpus_total(self) -> int:
        return NODE_TYPES[self.type]["gpus"]

    def price_per_hour(self) -> float:
        base = NODE_TYPES[self.type]["price_per_hour"]
        return base * 0.35 if self.interruptible else base

    def free_gpus(self, jobs: dict[str, Job]) -> int:
        used = sum(jobs[j].gpus for j in self.running_job_ids if j in jobs)
        return self.gpus_total - used

    @property
    def alive(self) -> bool:
        return self.state in (NodeState.LAUNCHING, NodeState.READY, NodeState.DRAINING)

    def billed_seconds(self, now: float, minimum: float = 600.0) -> float:
        """Per-second billing from launch, with a 10-minute minimum."""
        end = self.terminated_at if self.terminated_at is not None else now
        return max(end - self.launched_at, minimum if self.terminated_at is not None else 0.0)

    def cost(self, now: float, minimum: float = 600.0) -> float:
        return self.billed_seconds(now, minimum) / 3600.0 * self.price_per_hour()

    def to_dict(self, jobs: dict[str, Job], now: float) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "gpus_total": self.gpus_total,
            "gpus_free": self.free_gpus(jobs),
            "interruptible": self.interruptible,
            "state": self.state.value,
            "tenant": self.tenant,
            "launched_at": self.launched_at,
            "ready_at": self.ready_at,
            "terminated_at": self.terminated_at,
            "running_job_ids": list(self.running_job_ids),
            "idle_since": self.idle_since,
            "price_per_hour": round(self.price_per_hour(), 4),
            "cost_so_far": round(self.cost(now), 4),
        }
