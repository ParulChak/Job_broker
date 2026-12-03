"""Requirement 9: the HTTP surface, and the front end's one data call."""
import pytest
from fastapi.testclient import TestClient

from broker.api import create_app
from broker.config import BrokerConfig


@pytest.fixture
def client():
    app = create_app(":memory:", BrokerConfig(seed=5), speed=0, start_ticker=False)
    with TestClient(app) as c:
        yield c


def test_submit_returns_a_job_id(client):
    r = client.post("/jobs", json={"team": "vision", "gpus": 2, "est_minutes": 30})
    assert r.status_code == 201
    body = r.json()
    assert body["created"] is True and body["job"]["id"]
    assert body["job"]["state"] == "queued"


def test_repeating_the_idempotency_key_returns_the_same_job(client):
    payload = {"team": "vision", "gpus": 2, "est_minutes": 30,
               "idempotency_key": "ci-run-9"}
    first = client.post("/jobs", json=payload).json()
    second = client.post("/jobs", json=payload).json()
    assert second["created"] is False
    assert first["job"]["id"] == second["job"]["id"]
    assert client.get("/jobs").json()["count"] == 1


@pytest.mark.parametrize("bad", [
    {"team": "v", "gpus": 3, "est_minutes": 10},
    {"team": "v", "gpus": 2, "est_minutes": 10, "priority": "urgent"},
])
def test_bad_requests_are_rejected_with_400(client, bad):
    assert client.post("/jobs", json=bad).status_code == 400


def test_get_cancel_and_404s(client):
    jid = client.post("/jobs", json={"team": "v", "gpus": 1,
                                     "est_minutes": 10}).json()["job"]["id"]
    assert client.get(f"/jobs/{jid}").json()["id"] == jid
    assert client.post(f"/jobs/{jid}/cancel").json()["state"] == "cancelled"
    assert client.get("/jobs/j-nope").status_code == 404
    assert client.post("/jobs/j-nope/cancel").status_code == 404


def test_queue_is_returned_in_scheduling_order(client):
    client.post("/jobs", json={"team": "a", "gpus": 8, "est_minutes": 60,
                               "priority": "low"})
    client.post("/jobs", json={"team": "b", "gpus": 8, "est_minutes": 60,
                               "priority": "high"})
    q = client.get("/queue").json()["jobs"]
    assert q[0]["priority"] == "high"


def test_nodes_and_cost_appear_once_time_moves(client):
    client.post("/jobs", json={"team": "vision", "gpus": 4, "est_minutes": 30,
                               "actual_minutes": 30})
    client.post("/admin/advance", json={"minutes": 15})
    nodes = client.get("/nodes").json()["nodes"]
    assert nodes and nodes[0]["cost_so_far"] > 0
    cost = client.get("/cost").json()
    assert cost["totals"]["cost"] > 0
    assert any(t["team"] == "vision" for t in cost["teams"])


def test_state_endpoint_has_everything_the_page_needs(client):
    client.post("/jobs", json={"team": "vision", "gpus": 2, "est_minutes": 20,
                               "actual_minutes": 20})
    client.post("/admin/advance", json={"minutes": 10})
    s = client.get("/state").json()
    for key in ("now", "config", "counts", "capacity", "provider",
                "queue", "nodes", "running", "cost", "log"):
        assert key in s, key
    assert s["capacity"]["max_nodes"] == 10


def test_policy_can_be_switched_at_runtime(client):
    assert client.get("/config").json()["policy"] == "fair_share"
    r = client.post("/config", json={"policy": "fifo_priority", "idle_minutes": 3})
    assert r.json()["policy"] == "fifo_priority"
    assert r.json()["idle_minutes"] == 3
    assert client.post("/config", json={"policy": "nonsense"}).status_code == 400


def test_the_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Northwind Job Broker" in r.text
