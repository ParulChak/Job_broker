"""Requirements 1 and 4: submission, idempotency, lifecycle, cancellation."""
import pytest

from broker.clock import MINUTE
from broker.models import JobState


def test_submit_returns_queued_job_with_id(make_broker):
    b = make_broker()
    job, created = b.submit(team="vision", gpus=2, est_minutes=30)
    assert created and job.id and job.state is JobState.QUEUED


def test_same_idempotency_key_does_not_create_two_jobs(make_broker):
    b = make_broker()
    first, created1 = b.submit(team="vision", gpus=2, est_minutes=30,
                               idempotency_key="deploy-42")
    second, created2 = b.submit(team="vision", gpus=8, est_minutes=999,
                                idempotency_key="deploy-42")
    assert created1 is True and created2 is False
    assert first.id == second.id
    assert len([j for j in b.jobs.values()]) == 1
    # The replay must not change the original job either.
    assert second.gpus == 2 and second.est_minutes == 30


@pytest.mark.parametrize("gpus", [0, 3, 5, 16])
def test_invalid_gpu_count_is_rejected(make_broker, gpus):
    b = make_broker()
    with pytest.raises(ValueError):
        b.submit(team="vision", gpus=gpus, est_minutes=10)


def test_queued_job_can_be_cancelled_and_never_runs(make_broker):
    b = make_broker()
    job, _ = b.submit(team="vision", gpus=8, est_minutes=30)
    b.cancel(job.id)
    b.drain(horizon=3 * 3600)
    assert job.state is JobState.CANCELLED
    assert job.started_at is None


def test_running_job_can_be_cancelled_and_frees_its_gpus(make_broker):
    b = make_broker()
    job, _ = b.submit(team="vision", gpus=4, est_minutes=600, actual_minutes=600)
    b.drain(horizon=30 * MINUTE)
    assert job.state is JobState.RUNNING
    node = b.nodes[job.node_id]
    assert node.free_gpus(b.jobs) == node.gpus_total - 4

    b.cancel(job.id)
    assert job.state is JobState.CANCELLED
    assert node.free_gpus(b.jobs) == node.gpus_total
    assert node.tenant is None


def test_lifecycle_reaches_succeeded(make_broker):
    b = make_broker()
    job, _ = b.submit(team="vision", gpus=1, est_minutes=5, actual_minutes=5)
    b.drain(horizon=4 * 3600)
    assert job.state is JobState.SUCCEEDED
    assert job.started_at is not None and job.ended_at > job.started_at


def test_failed_outcome_is_reported_as_failed(make_broker):
    b = make_broker()
    job, _ = b.submit(team="vision", gpus=1, est_minutes=5, actual_minutes=5,
                      outcome="failed")
    b.drain(horizon=4 * 3600)
    assert job.state is JobState.FAILED


def test_external_completion_call_ends_the_job(make_broker):
    b = make_broker()
    job, _ = b.submit(team="vision", gpus=1, est_minutes=600, actual_minutes=600)
    b.drain(horizon=30 * MINUTE)
    assert job.state is JobState.RUNNING
    b.complete(job.id)
    assert job.state is JobState.SUCCEEDED
