"""Requirements 6 and 7: cost attribution and restart safety."""
import os
import tempfile

from broker.broker import Broker
from broker.clock import MINUTE
from broker.config import BrokerConfig
from broker.cost import cost_report
from broker.models import JobState, NodeState
from broker.store import Store


def test_idle_time_is_charged_to_the_team_that_caused_the_node(make_broker):
    """One 1-GPU job alone on a node for 10 minutes. The team pays for the
    whole node, not for one GPU: that is the pressure we want."""
    b = make_broker(idle_minutes=1)
    job, _ = b.submit(team="vision", gpus=1, est_minutes=10, actual_minutes=10)
    b.drain(horizon=6 * 3600)
    rep = cost_report(b.store, b.clock.now())
    vision = next(r for r in rep["teams"] if r["team"] == "vision")
    assert vision["idle_cost"] > 0
    assert vision["total_cost"] > vision["busy_cost"]
    # Every rupee the provider charged lands on a team.
    assert abs(rep["totals"]["cost"] - rep["totals"]["provider_bill"]) < 0.02


def test_gpu_hours_are_requested_gpus_times_hours_run(make_broker):
    b = make_broker()
    b.submit(team="vision", gpus=4, est_minutes=60, actual_minutes=60)
    b.drain(horizon=12 * 3600)
    rep = cost_report(b.store, b.clock.now())
    vision = next(r for r in rep["teams"] if r["team"] == "vision")
    assert abs(vision["gpu_hours"] - 4.0) < 0.01


def test_a_node_that_ran_nothing_becomes_visible_overhead(make_broker, monkeypatch):
    """The 3% of launches that never come up are billed for 15 minutes and
    belong to no team. They must not vanish from the report."""
    b = make_broker()
    real = b.provider.launch_node

    def always_dead(node_type, now, interruptible=False):
        rec = real(node_type, now, interruptible=interruptible)
        rec["ready_at"], rec["fails_at"] = None, now + 15 * MINUTE
        rec["interrupt_at"] = None
        return rec

    monkeypatch.setattr(b.provider, "launch_node", always_dead)
    b.submit(team="vision", gpus=2, est_minutes=10, actual_minutes=10)
    b.drain(horizon=90 * MINUTE)
    rep = cost_report(b.store, b.clock.now())
    assert rep["totals"]["overhead_cost"] > 0
    assert any(n.state is NodeState.FAILED for n in b.nodes.values())


def test_cost_window_excludes_work_outside_it(make_broker):
    b = make_broker()
    b.submit(team="vision", gpus=1, est_minutes=10, actual_minutes=10)
    b.drain(horizon=6 * 3600)
    now = b.clock.now()
    full = cost_report(b.store, now)
    later = cost_report(b.store, now, start=now - 1.0, end=now)
    assert full["totals"]["cost"] > later["totals"]["cost"]


def test_restart_keeps_jobs_nodes_and_cost_history():
    """Stop the service dead, start it again on the same DB, and carry on."""
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "broker.db")
        cfg = BrokerConfig(seed=5)

        first = Broker(Store(db), cfg)
        running, _ = first.submit(team="vision", gpus=4, est_minutes=240,
                                  actual_minutes=240, idempotency_key="long")
        queued, _ = first.submit(team="nlp", gpus=8, est_minutes=30,
                                 actual_minutes=30, idempotency_key="waiting")
        first.drain(horizon=20 * MINUTE)
        assert running.state is JobState.RUNNING
        stopped_at = first.clock.now()
        live_nodes = {n.id for n in first.live_nodes()}
        first.store.close()

        # --- process dies here ---

        second = Broker(Store(db), cfg)
        assert second.clock.now() == stopped_at          # time resumes, not restarts
        assert {n.id for n in second.live_nodes()} == live_nodes
        assert second.jobs[running.id].state is JobState.RUNNING
        assert second.jobs[queued.id].state in (JobState.QUEUED, JobState.RUNNING)

        # Idempotency survives too: the key is in the DB, not in memory.
        again, created = second.submit(team="vision", gpus=4, est_minutes=240,
                                       idempotency_key="long")
        assert created is False and again.id == running.id

        # And the work actually finishes after the restart.
        second.drain(horizon=48 * 3600)
        assert second.jobs[running.id].state is JobState.SUCCEEDED
        rep = cost_report(second.store, second.clock.now())
        assert rep["totals"]["cost"] > 0
        # Nodes that were alive before the restart are still billing from
        # their original launch time, not from the restart.
        assert any(n.launched_at < stopped_at for n in second.nodes.values())
        second.store.close()


def test_restart_does_not_lose_a_queued_job():
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "broker.db")
        first = Broker(Store(db), BrokerConfig(seed=5))
        job, _ = first.submit(team="vision", gpus=8, est_minutes=20,
                              actual_minutes=20, idempotency_key="q")
        first.store.close()
        second = Broker(Store(db), BrokerConfig(seed=5))
        assert job.id in second.jobs
        second.drain(horizon=24 * 3600)
        assert second.jobs[job.id].state is JobState.SUCCEEDED
        second.store.close()
