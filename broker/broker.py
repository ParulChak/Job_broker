"""The Job Broker core.

One class, driven by an event queue on a simulated clock. The HTTP API and
the trace replay are both thin drivers over this; nothing here knows or
cares which one is in charge.

Event kinds:
    node_ready        provider finished booting a node
    node_failed       provider gave up on a launch (15 min, 3% of launches)
    job_end           the simulator ends a job at its actual duration
    spot_notice       2-minute warning on an interruptible node
    spot_reclaim      the provider takes the node back
    tick              housekeeping: idle reaper + re-run the scheduler
"""
from __future__ import annotations

import itertools
import math
import uuid

from .clock import MINUTE, EventQueue, SimClock
from .config import BrokerConfig
from .models import (NODE_TYPES, VALID_GPU_REQUESTS, Job, JobState, Node,
                     NodeState, Priority, smallest_type_for)
from .provider import (INTERRUPT_WARNING, CapacityUnavailable, FakeProvider)
from .scheduler import TeamUsage, make_policy
from .store import Store

BILLING_MINIMUM = 600.0


class Broker:
    def __init__(self, store: Store, config: BrokerConfig | None = None,
                 clock: SimClock | None = None) -> None:
        self.cfg = config or BrokerConfig()
        self.store = store
        self.clock = clock or SimClock()
        self.events = EventQueue()
        self.provider = FakeProvider(seed=self.cfg.seed, max_alive=self.cfg.max_nodes)
        self.policy = make_policy(self.cfg.policy)
        self.usage = TeamUsage()
        self.jobs: dict[str, Job] = {}
        self.nodes: dict[str, Node] = {}
        self._job_ids = itertools.count(1)
        self._backoff = 0.0
        self._launch_blocked_until = 0.0
        # Exactly one tick is ever armed. Without this the tick re-arms itself
        # from inside _schedule, which is called from the tick handler, and the
        # event heap grows without bound.
        self._tick_pending: float | None = None
        self._tick_seq: int | None = None
        self.log: list[str] = []
        self._load()

    # ---------------------------------------------------------------- state
    def _load(self) -> None:
        """Requirement 7. Rebuild memory, then rebuild timers from facts."""
        self.jobs = self.store.load_jobs()
        self.nodes, plans = self.store.load_nodes()
        self.clock.set_now(self.store.get_meta("sim_now", 0.0))
        self.clock.reanchor()
        snap = self.store.get_meta("provider")
        if snap:
            self.provider.restore(snap)
        self.usage.restore(self.store.get_meta("team_usage", {}))
        self._backoff = self.store.get_meta("backoff", 0.0)
        self._launch_blocked_until = self.store.get_meta("launch_blocked_until", 0.0)
        n = self.store.get_meta("job_counter", 0)
        self._job_ids = itertools.count(n + 1)

        # Re-attach running jobs to their nodes, in a deterministic order.
        for job in sorted(self.jobs.values(), key=lambda j: j.id):
            if job.state is JobState.RUNNING and job.node_id in self.nodes:
                self.nodes[job.node_id].running_job_ids.append(job.id)

        now = self.clock.now()
        for node in self.nodes.values():
            if not node.alive:
                continue
            plan = plans.get(node.id, {})
            if node.state is NodeState.LAUNCHING:
                if plan.get("ready_at") is not None:
                    self.events.push(max(plan["ready_at"], now), "node_ready", node.id)
                elif plan.get("fails_at") is not None:
                    self.events.push(max(plan["fails_at"], now), "node_failed", node.id)
                else:
                    self.events.push(now, "node_failed", node.id)
            if node.interrupt_at is not None and node.state is not NodeState.DRAINING:
                self._schedule_interrupt(node)
        for job in self.jobs.values():
            if job.state is JobState.RUNNING and job.started_at is not None:
                end = job.started_at + (job.actual_minutes or job.est_minutes) * MINUTE
                self.events.push(max(end, now), "job_end", job.id)
        self._arm_tick(now + self.cfg.tick_seconds)
        self._say("recovered: %d jobs, %d live nodes" %
                  (len(self.jobs), sum(1 for n in self.nodes.values() if n.alive)))

    def _persist_meta(self) -> None:
        self.store.set_meta("sim_now", self.clock.now())
        self.store.set_meta("provider", self.provider.snapshot())
        self.store.set_meta("team_usage", self.usage.snapshot())
        self.store.set_meta("backoff", self._backoff)
        self.store.set_meta("launch_blocked_until", self._launch_blocked_until)
        self.store.set_meta("config", self.cfg.to_dict())

    def _say(self, msg: str) -> None:
        self.log.append(f"[{self.clock.now():10.0f}] {msg}")
        if len(self.log) > 400:
            del self.log[:200]

    # ----------------------------------------------------------- public API
    def submit(self, team: str, gpus: int, est_minutes: float, priority: str = "normal",
               idempotency_key: str | None = None, actual_minutes: float | None = None,
               outcome: str = "succeeded", submitted_at: float | None = None) -> tuple[Job, bool]:
        """Requirement 1. Returns (job, created). Replaying a key is a no-op."""
        if gpus not in VALID_GPU_REQUESTS:
            raise ValueError(f"gpus must be one of {VALID_GPU_REQUESTS}, got {gpus}")
        if est_minutes <= 0:
            raise ValueError("est_minutes must be positive")
        key = idempotency_key or str(uuid.uuid4())
        existing = self.store.job_by_key(key)
        if existing:
            return self.jobs[existing], False

        job = Job(
            id=f"j-{next(self._job_ids):06d}",
            idempotency_key=key,
            team=team,
            gpus=gpus,
            est_minutes=float(est_minutes),
            priority=Priority(priority),
            submitted_at=self.clock.now() if submitted_at is None else submitted_at,
            actual_minutes=actual_minutes,
            outcome=outcome,
        )
        self.jobs[job.id] = job
        self.store.save_job(job)
        self.store.set_meta("job_counter", int(job.id.split("-")[1]))
        self._schedule()
        self._persist_meta()
        return job, True

    def cancel(self, job_id: str) -> Job:
        """Requirement 4. Cancellable while queued or while running."""
        job = self.jobs[job_id]
        if job.state.terminal:
            return job
        if job.state is JobState.RUNNING:
            self._finish(job, JobState.CANCELLED)
        else:
            job.state = JobState.CANCELLED
            job.ended_at = self.clock.now()
            self.store.save_job(job)
            self._say(f"{job.id} cancelled while queued")
        self._schedule()
        self._persist_meta()
        return job

    def complete(self, job_id: str, outcome: str = "succeeded") -> Job:
        """Completion reported by an external call rather than the sim clock."""
        job = self.jobs[job_id]
        if job.state is not JobState.RUNNING:
            return job
        self._finish(job, JobState.SUCCEEDED if outcome == "succeeded" else JobState.FAILED)
        self._schedule()
        self._persist_meta()
        return job

    @property
    def queue(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.state is JobState.QUEUED]

    def ordered_queue(self) -> list[Job]:
        return self.policy.order(self.queue, self.clock.now(), self.usage,
                                 self._inflight_gpu_seconds())

    def live_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.alive]

    # ------------------------------------------------------------- the loop
    def run_until(self, until: float) -> int:
        """Process every event at or before `until`, then advance the clock."""
        processed = 0
        while True:
            entry = self.events.pop_due(until)
            if entry is None:
                break
            self.clock.set_now(entry.at)
            self._handle(entry.kind, entry.payload)
            processed += 1
        if until != math.inf and until > self.clock.now():
            self.clock.set_now(until)
        self._persist_meta()
        return processed

    def drain(self, horizon: float = math.inf, max_events: int = 5_000_000) -> int:
        """Run until nothing is left to do. Used by the trace replay."""
        processed = 0
        while processed < max_events:
            nxt = self.events.peek_time()
            if nxt == math.inf or nxt > horizon:
                break
            entry = self.events.pop_due(nxt)
            if entry is None:
                break
            self.clock.set_now(entry.at)
            self._handle(entry.kind, entry.payload)
            processed += 1
        self._persist_meta()
        return processed

    def _handle(self, kind: str, payload) -> None:
        if kind == "tick":
            self._tick_pending = None
            self._tick_seq = None
            self._reap_idle()
            self._schedule()        # re-arms the tick if there is work left
        elif kind == "node_ready":
            self._on_node_ready(payload)
        elif kind == "node_failed":
            self._on_node_failed(payload)
        elif kind == "job_end":
            self._on_job_end(payload)
        elif kind == "spot_notice":
            self._on_spot_notice(payload)
        elif kind == "spot_reclaim":
            self._on_spot_reclaim(payload)
        elif kind == "submit":
            self.submit(**payload)
        else:
            raise ValueError(f"unknown event {kind!r}")

    def _any_work_left(self) -> bool:
        return bool(self.queue) or any(n.alive for n in self.nodes.values())

    def _arm_tick(self, at: float) -> None:
        """Keep at most one pending tick, at the earliest time asked for."""
        if self._tick_pending is not None and self._tick_pending <= at:
            return
        if self._tick_seq is not None:
            self.events.cancel(self._tick_seq)
        self._tick_pending = at
        self._tick_seq = self.events.push(at, "tick")

    def _ensure_tick(self) -> None:
        if self._any_work_left():
            self._arm_tick(self.clock.now() + self.cfg.tick_seconds)

    # ------------------------------------------------------------- handlers
    def _on_node_ready(self, node_id: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.state is not NodeState.LAUNCHING:
            return
        node.state = NodeState.READY
        node.ready_at = self.clock.now()
        node.idle_since = self.clock.now()
        self.store.save_node(node)
        self._say(f"{node.id} ({node.type}) ready after "
                  f"{(node.ready_at - node.launched_at)/60:.1f}m")
        self._schedule()

    def _on_node_failed(self, node_id: str) -> None:
        """3% of launches never come up. We paid for all 15 minutes."""
        node = self.nodes.get(node_id)
        if node is None or node.state is not NodeState.LAUNCHING:
            return
        node.state = NodeState.FAILED
        node.terminated_at = self.clock.now()
        self.provider.terminate_node(node.id, self.clock.now())
        self.store.save_node(node)
        self._say(f"{node.id} never became ready; billed "
                  f"{(node.terminated_at - node.launched_at)/60:.0f}m for nothing")
        self._schedule()

    def _on_job_end(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job is None or job.state is not JobState.RUNNING:
            return
        final = {"failed": JobState.FAILED,
                 "cancelled": JobState.CANCELLED}.get(job.outcome, JobState.SUCCEEDED)
        self._finish(job, final)
        self._schedule()

    def _on_spot_notice(self, node_id: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or not node.alive:
            return
        node.state = NodeState.DRAINING
        self.store.save_node(node)
        self._say(f"{node.id} interruption notice (2 min)")
        self.events.push(self.clock.now() + INTERRUPT_WARNING, "spot_reclaim", node_id)
        # Give the scheduler the 2 minutes of warning to start replacements.
        self._schedule()

    def _on_spot_reclaim(self, node_id: str) -> None:
        """Decision: jobs on a reclaimed node are requeued from the start.

        We assume no checkpointing (nothing real runs, and the brief gives us
        no checkpoint story). The job keeps its original submitted_at so its
        wait time reflects the full ordeal, and gets +1 effective priority via
        the restart count so it does not go to the back of a queue it has
        already waited through.
        """
        node = self.nodes.get(node_id)
        if node is None:
            return
        for jid in list(node.running_job_ids):
            job = self.jobs.get(jid)
            if job is None or job.state is not JobState.RUNNING:
                continue
            self._record_usage(job, self.clock.now())
            job.state = JobState.QUEUED
            job.restarts += 1
            job.node_id = None
            job.started_at = None
            job.note = f"requeued after interruption x{job.restarts}"
            self.store.save_job(job)
            self._say(f"{job.id} requeued: {node.id} reclaimed")
        node.running_job_ids.clear()
        self._terminate(node, reason="reclaimed by provider")
        self._schedule()

    # ------------------------------------------------------- job transitions
    def _start(self, job: Job, node: Node) -> None:
        job.state = JobState.RUNNING
        job.started_at = self.clock.now()
        job.node_id = node.id
        node.running_job_ids.append(job.id)
        node.tenant = job.team
        node.idle_since = None
        self.store.save_job(job)
        self.store.save_node(node)
        runtime = (job.actual_minutes if job.actual_minutes is not None else job.est_minutes)
        self.events.push(self.clock.now() + runtime * MINUTE, "job_end", job.id)
        self._say(f"{job.id} [{job.team}/{job.priority.value}/{job.gpus}gpu] started on "
                  f"{node.id} after {job.wait_seconds/60:.1f}m wait")
        self._ensure_tick()

    def _finish(self, job: Job, state: JobState) -> None:
        now = self.clock.now()
        self._record_usage(job, now)
        job.state = state
        job.ended_at = now
        node = self.nodes.get(job.node_id) if job.node_id else None
        if node is not None and job.id in node.running_job_ids:
            node.running_job_ids.remove(job.id)
            if not node.running_job_ids:
                node.idle_since = now
                node.tenant = None
            self.store.save_node(node)
        self.store.save_job(job)
        self._say(f"{job.id} {state.value}")

    def _record_usage(self, job: Job, now: float) -> None:
        """Append to the ledger and charge the fairness accounting."""
        if job.started_at is None or job.node_id is None:
            return
        seconds = max(0.0, now - job.started_at)
        if seconds <= 0:
            return
        self.store.add_usage(job.id, job.node_id, job.team, job.gpus,
                             job.started_at, now)
        self.usage.add(job.team, job.gpus * seconds, now)

    def _inflight_gpu_seconds(self) -> dict[str, float]:
        """GPU-seconds a team's running jobs have accrued but not yet booked.

        Without this, a team could take eight GPUs and keep its fairness
        number at zero until the jobs finish.
        """
        now = self.clock.now()
        out: dict[str, float] = {}
        for j in self.jobs.values():
            if j.state is JobState.RUNNING and j.started_at is not None:
                out[j.team] = out.get(j.team, 0.0) + j.gpus * (now - j.started_at)
        return out

    # ------------------------------------------------------------ scheduling
    def _can_share(self, node: Node, job: Job) -> bool:
        if node.state is not NodeState.READY:
            return False
        if node.free_gpus(self.jobs) < job.gpus:
            return False
        if self.cfg.single_tenant and node.tenant not in (None, job.team):
            return False
        if node.interruptible and not self._spot_ok(job):
            return False
        return True

    def _spot_ok(self, job: Job) -> bool:
        return (job.priority is not Priority.HIGH
                and job.est_minutes <= self.cfg.interruptible_max_minutes)

    def _best_fit(self, job: Job) -> Node | None:
        """Tightest fit wins: keeps big holes open for big jobs."""
        candidates = [n for n in self.nodes.values() if self._can_share(n, job)]
        if not candidates:
            return None
        return min(candidates, key=lambda n: (n.free_gpus(self.jobs) - job.gpus,
                                              not n.interruptible, n.id))

    def _team_caps(self) -> dict[str, float]:
        """Equal share of cluster GPUs, but only while others are waiting."""
        if not self.policy.team_cap_enabled():
            return {}
        waiting_teams = {j.team for j in self.queue}
        running_teams = {j.team for j in self.jobs.values() if j.state is JobState.RUNNING}
        active = waiting_teams | running_teams
        if len(waiting_teams) <= 1:
            return {}            # nobody is being crowded out; stay work-conserving
        total_gpus = sum(n.gpus_total for n in self.live_nodes()) or \
            NODE_TYPES["g8"]["gpus"] * self.cfg.max_nodes
        share = total_gpus / max(1, len(active))
        return {t: share for t in active}

    def _running_gpus_by_team(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for j in self.jobs.values():
            if j.state is JobState.RUNNING:
                out[j.team] = out.get(j.team, 0) + j.gpus
        return out

    def _schedule(self) -> None:
        """Requirement 2. Place what fits; launch for what does not.

        Note what the fairness cap does NOT do here: it never stops a job
        landing on a GPU that is already running and already paid for. An
        earlier version checked the cap in this loop, and the trace showed
        why that is wrong -- during the 06:10 burst one team was held to its
        share while half the cluster sat idle, because the teams it was
        being fair to had nothing to run. The cap belongs on *launching new
        nodes*, which is the scarce, expensive decision. See _launch_candidate.
        """
        unplaced: list[Job] = []
        for job in self.ordered_queue():
            node = self._best_fit(job)
            if node is not None:
                self._start(job, node)
            else:
                unplaced.append(job)

        if unplaced:
            self._maybe_launch(unplaced)
        self._ensure_tick()

    def _launch_candidate(self, unplaced: list[Job]) -> Job:
        """Which blocked job we are willing to buy a new node for.

        This is where fairness between teams actually bites: a team already
        over its share does not get the cluster's next node while another
        team is waiting for one. If every waiting team is over share, we
        launch for the head of the queue anyway rather than stalling.
        """
        caps = self._team_caps()
        if not caps:
            return unplaced[0]
        running = self._running_gpus_by_team()
        for job in unplaced:
            cap = caps.get(job.team)
            if cap is None or running.get(job.team, 0) + job.gpus <= cap:
                return job
        return unplaced[0]

    def _pending_capacity(self) -> dict[str, int]:
        """GPUs already paid for but not yet usable, by node id."""
        return {n.id: n.gpus_total for n in self.nodes.values()
                if n.state is NodeState.LAUNCHING}

    def _maybe_launch(self, unplaced: list[Job]) -> None:
        """Launch at most one node per scheduling pass.

        One per pass is deliberate. Capacity failures are bursty and boots
        take 4-8 minutes, so firing off five launches the instant a queue
        forms is how you end up paying for five nodes to serve one spike.
        The tick (every 30s) will launch another if the queue is still there.
        """
        now = self.clock.now()
        if now < self._launch_blocked_until:
            return
        incoming = sum(self._pending_capacity().values())
        demand = sum(j.gpus for j in unplaced)
        if incoming >= demand:
            return              # capacity is already on the way
        if len(self.provider.alive_ids) >= self.cfg.max_nodes:
            return

        job = self._launch_candidate(unplaced)
        node_type = self._choose_type(unplaced, job)
        interruptible = self.cfg.use_interruptible and self._spot_ok(job)
        try:
            rec = self.provider.launch_node(node_type, now, interruptible=interruptible)
        except CapacityUnavailable as exc:
            self._backoff = min(self.cfg.backoff_max,
                                max(self.cfg.backoff_start, self._backoff * 2))
            self._launch_blocked_until = now + self._backoff
            self._say(f"launch {node_type} refused ({exc}); backing off "
                      f"{self._backoff:.0f}s")
            self._arm_tick(self._launch_blocked_until)
            return

        self._backoff = 0.0
        node = Node(id=rec["node_id"], type=rec["type"],
                    interruptible=rec["interruptible"], state=NodeState.LAUNCHING,
                    launched_at=rec["launched_at"], interrupt_at=rec["interrupt_at"])
        self.nodes[node.id] = node
        self.store.save_node(node, planned_ready_at=rec["ready_at"],
                             planned_fails_at=rec["fails_at"])
        if rec["ready_at"] is not None:
            self.events.push(rec["ready_at"], "node_ready", node.id)
        else:
            self.events.push(rec["fails_at"], "node_failed", node.id)
        if rec["interrupt_at"] is not None:
            self._schedule_interrupt(node)
        self._say(f"launched {node.id} ({node.type}"
                  f"{', interruptible' if interruptible else ''}) for {job.id}; "
                  f"queue={len(self.queue)}")

    def _schedule_interrupt(self, node: Node) -> None:
        at = max(self.clock.now(), (node.interrupt_at or 0) - INTERRUPT_WARNING)
        self.events.push(at, "spot_notice", node.id)

    def _choose_type(self, unplaced: list[Job], head: Job) -> str:
        """Pick a node that fits the blocked job, sized to the queue behind it.

        Buying a g8 for a single 1-GPU job is how an idle-time bill of a
        third gets built. We size up only when the waiting work for the same
        team actually fills the bigger box.
        """
        base = smallest_type_for(head.gpus) or "g8"
        same_team_demand = sum(j.gpus for j in unplaced
                               if j.team == head.team or not self.cfg.single_tenant)
        for name in ("g1", "g4", "g8"):
            if NODE_TYPES[name]["gpus"] >= max(head.gpus, min(same_team_demand, 8)):
                return name if NODE_TYPES[name]["gpus"] >= head.gpus else base
        return base

    # ---------------------------------------------------------- idle reaper
    def _reap_idle(self) -> None:
        """Requirement 3, with one refinement.

        A node is terminated once it has been empty for longer than the
        configured threshold -- but never before its 10-minute billing
        minimum is up (you have already paid; throwing it away buys nothing)
        and never while a queued job could actually use it.
        """
        now = self.clock.now()
        threshold = self.cfg.idle_minutes * MINUTE
        queued = self.queue
        for node in list(self.live_nodes()):
            if node.state is not NodeState.READY or node.running_job_ids:
                continue
            if node.idle_since is None:
                node.idle_since = now
                continue
            if now - node.idle_since < threshold:
                continue
            if now - node.launched_at < BILLING_MINIMUM:
                continue
            if any(self._can_share(node, j) for j in queued):
                continue
            self._terminate(node, reason=f"idle {(now - node.idle_since)/60:.1f}m")

    def _terminate(self, node: Node, reason: str) -> None:
        node.state = NodeState.TERMINATED
        node.terminated_at = self.clock.now()
        self.provider.terminate_node(node.id, node.terminated_at)
        self.store.save_node(node)
        self._say(f"{node.id} terminated ({reason}); billed "
                  f"{node.billed_seconds(node.terminated_at)/60:.1f}m "
                  f"= ${node.cost(node.terminated_at):.2f}")
