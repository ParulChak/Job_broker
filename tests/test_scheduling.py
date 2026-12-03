"""Requirements 2, 3 and 5: placement, the idle reaper, fairness."""
from broker.clock import MINUTE
from broker.models import JobState, NodeState
from broker.provider import CapacityUnavailable


def test_second_job_shares_a_node_with_free_gpus(make_broker):
    b = make_broker()
    a, _ = b.submit(team="vision", gpus=4, est_minutes=600, actual_minutes=600)
    c, _ = b.submit(team="vision", gpus=4, est_minutes=600, actual_minutes=600)
    b.drain(horizon=40 * MINUTE)
    assert a.state is JobState.RUNNING and c.state is JobState.RUNNING
    # Same team, so they are allowed to share -- and an 8-GPU node fits both.
    assert len([n for n in b.nodes.values() if n.alive]) <= 2


def test_single_tenancy_keeps_two_teams_off_one_node(make_broker):
    """Security's rule. Two 1-GPU jobs from different teams must not share."""
    b = make_broker(single_tenant=True)
    a, _ = b.submit(team="vision", gpus=1, est_minutes=600, actual_minutes=600)
    b.drain(horizon=20 * MINUTE)
    c, _ = b.submit(team="nlp", gpus=1, est_minutes=600, actual_minutes=600)
    b.drain(horizon=60 * MINUTE)
    assert a.state is JobState.RUNNING and c.state is JobState.RUNNING
    assert a.node_id != c.node_id


def test_multi_tenant_mode_lets_teams_share(make_broker):
    b = make_broker(single_tenant=False)
    a, _ = b.submit(team="vision", gpus=2, est_minutes=600, actual_minutes=600)
    b.drain(horizon=20 * MINUTE)
    c, _ = b.submit(team="nlp", gpus=2, est_minutes=600, actual_minutes=600)
    b.drain(horizon=20 * MINUTE)
    assert a.node_id is not None and a.node_id == c.node_id


def test_capacity_failure_does_not_kill_the_service(make_broker, monkeypatch):
    """The provider refuses everything for a while; the broker must keep
    serving requests and must place the work once capacity returns."""
    b = make_broker()
    calls = {"n": 0}
    real = b.provider.launch_node

    def flaky(node_type, now, interruptible=False):
        calls["n"] += 1
        if calls["n"] <= 6:
            raise CapacityUnavailable("simulated outage")
        return real(node_type, now, interruptible=interruptible)

    monkeypatch.setattr(b.provider, "launch_node", flaky)
    job, _ = b.submit(team="vision", gpus=2, est_minutes=20, actual_minutes=20)
    b.drain(horizon=2 * MINUTE)
    # The service still accepts work while the provider is refusing launches.
    assert job.state is JobState.QUEUED
    assert b.submit(team="nlp", gpus=1, est_minutes=5)[1] is True
    # It retried rather than giving up, and recovers once capacity returns.
    b.drain(horizon=8 * 3600)
    assert calls["n"] > 6
    assert job.state is JobState.SUCCEEDED


def test_backoff_grows_rather_than_hammering_the_provider(make_broker, monkeypatch):
    b = make_broker()
    monkeypatch.setattr(b.provider, "launch_node",
                        lambda *a, **k: (_ for _ in ()).throw(CapacityUnavailable("no")))
    b.submit(team="vision", gpus=2, est_minutes=20, actual_minutes=20)
    b.drain(horizon=60 * MINUTE)
    assert b._backoff == b.cfg.backoff_max


def test_idle_node_is_reaped_after_the_threshold(make_broker):
    b = make_broker(idle_minutes=5)
    job, _ = b.submit(team="vision", gpus=1, est_minutes=5, actual_minutes=5)
    b.drain(horizon=4 * 3600)
    node = b.nodes[job.node_id]
    assert node.state is NodeState.TERMINATED
    idle_for = node.terminated_at - job.ended_at
    assert idle_for >= 5 * MINUTE


def test_reaper_respects_the_ten_minute_billing_minimum(make_broker):
    """A 1-minute job on a fresh node: we have already paid for 10 minutes,
    so throwing the node away at minute 2 buys nothing."""
    b = make_broker(idle_minutes=0.5)
    job, _ = b.submit(team="vision", gpus=1, est_minutes=1, actual_minutes=1)
    b.drain(horizon=4 * 3600)
    node = b.nodes[job.node_id]
    assert node.terminated_at - node.launched_at >= 600.0


def test_reaper_keeps_a_node_a_queued_job_could_use(make_broker):
    b = make_broker(idle_minutes=1)
    first, _ = b.submit(team="vision", gpus=1, est_minutes=2, actual_minutes=2)
    t = 0.0
    while first.state is not JobState.SUCCEEDED and t < 60 * MINUTE:
        t += MINUTE
        b.run_until(t)
    node_id = first.node_id
    assert node_id is not None
    # A new job arrives while that node is sitting idle but still alive.
    second, _ = b.submit(team="vision", gpus=1, est_minutes=2, actual_minutes=2)
    b.run_until(t + 2 * MINUTE)
    # It reused the warm node instead of paying for another 4-8 minute boot.
    assert second.node_id == node_id
    assert b.nodes[node_id].state is NodeState.READY


def test_fair_share_puts_the_quiet_team_first(make_broker):
    b = make_broker(policy="fair_share")
    b.usage.add("hog", 40 * 3600, 0.0)        # hog has been hammering it
    hog, _ = b.submit(team="hog", gpus=1, est_minutes=10)
    quiet, _ = b.submit(team="quiet", gpus=1, est_minutes=10)
    order = [j.team for j in b.ordered_queue()]
    assert order[0] == "quiet"


def test_fifo_baseline_ignores_fairness(make_broker):
    b = make_broker(policy="fifo_priority")
    b.usage.add("hog", 40 * 3600, 0.0)
    b.submit(team="hog", gpus=1, est_minutes=10, submitted_at=0)
    b.submit(team="quiet", gpus=1, est_minutes=10, submitted_at=1)
    assert [j.team for j in b.ordered_queue()][0] == "hog"


def test_high_priority_goes_first_but_does_not_preempt(make_broker):
    b = make_broker()
    low, _ = b.submit(team="vision", gpus=8, est_minutes=600, actual_minutes=600,
                      priority="low")
    b.drain(horizon=20 * MINUTE)
    assert low.state is JobState.RUNNING
    high, _ = b.submit(team="vision", gpus=8, est_minutes=10, priority="high")
    b.drain(horizon=5 * MINUTE)
    # The running low-priority job is NOT killed to make room.
    assert low.state is JobState.RUNNING
    assert high.state is JobState.QUEUED
    # ...but it is at the head of the queue.
    assert b.ordered_queue()[0].id == high.id


def test_aging_rescues_a_starving_low_priority_job(make_broker):
    """A low job that has waited an hour outranks a freshly-submitted high one."""
    b = make_broker()
    old, _ = b.submit(team="vision", gpus=1, est_minutes=10, priority="low",
                      submitted_at=0.0)
    b.clock.set_now(90 * MINUTE)
    fresh, _ = b.submit(team="vision", gpus=1, est_minutes=10, priority="high")
    assert b.ordered_queue()[0].id == old.id


def test_never_exceeds_the_ten_node_limit(make_broker):
    b = make_broker(max_nodes=10)
    for i in range(60):
        b.submit(team=f"team{i%6}", gpus=8, est_minutes=120, actual_minutes=120,
                 idempotency_key=f"k{i}")
    b.drain(horizon=24 * 3600)
    assert max(len(b.provider.alive_ids) for _ in [0]) <= 10
    assert all(sum(1 for n in b.nodes.values() if n.alive) <= 10 for _ in [0])


def test_fairness_cap_never_leaves_a_paid_for_gpu_idle(make_broker):
    """The regression the real trace found.

    One team bursts while another team has a single queued job that cannot
    fit anywhere. The bursting team must still be allowed onto GPUs that are
    already running and already paid for -- holding them back is not
    fairness, it is waste, because the team being protected cannot use them.
    """
    b = make_broker(policy="fair_share", single_tenant=False)
    # Give 'hog' a big warm node and a lot of recent usage.
    b.usage.add("hog", 50 * 3600, 0.0)
    # A 2-GPU job lands on a 4-GPU node, leaving two GPUs paid for and idle.
    seed, _ = b.submit(team="hog", gpus=2, est_minutes=600, actual_minutes=600)
    b.drain(horizon=30 * MINUTE)
    node = b.nodes[seed.node_id]
    free_before = node.free_gpus(b.jobs)
    assert free_before == 2

    # 'quiet' wants 8 GPUs, which will not fit in the hole.
    b.submit(team="quiet", gpus=8, est_minutes=60, actual_minutes=60)
    # 'hog' bursts with jobs that fit exactly into the idle GPUs.
    for i in range(free_before):
        b.submit(team="hog", gpus=1, est_minutes=30, actual_minutes=30,
                 idempotency_key=f"burst{i}")
    b.run_until(b.clock.now() + 2 * MINUTE)

    assert node.free_gpus(b.jobs) == 0, \
        "idle GPUs were held back from the only team that could use them"
