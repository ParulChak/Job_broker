"""The trace loader's repair rules, and the replay end to end."""
import csv

import pytest

from broker.config import BrokerConfig
from broker.replay import percentile, run
from broker.trace import load_trace, synthesise

ROWS = [
    # clean
    {"job_id": "a1", "team": "vision", "gpus": "4", "est_minutes": "30",
     "actual_minutes": "28", "priority": "high", "submitted_at": "2026-11-02T00:00:00Z",
     "status": "succeeded"},
    # gpus not a legal size -> rounded up
    {"job_id": "a2", "team": "nlp", "gpus": "3", "est_minutes": "10",
     "actual_minutes": "10", "priority": "normal", "submitted_at": "2026-11-02T00:05:00Z",
     "status": "succeeded"},
    # missing team, missing estimate, negative actual, unknown priority
    {"job_id": "a3", "team": "", "gpus": "1", "est_minutes": "",
     "actual_minutes": "-15", "priority": "urgent", "submitted_at": "2026-11-02T00:10:00Z",
     "status": "cancelled"},
    # duplicate id
    {"job_id": "a1", "team": "speech", "gpus": "2", "est_minutes": "5",
     "actual_minutes": "5", "priority": "low", "submitted_at": "2026-11-02T00:15:00Z",
     "status": "failed"},
    # no submission time at all -> this is the one we drop
    {"job_id": "a5", "team": "vision", "gpus": "2", "est_minutes": "5",
     "actual_minutes": "5", "priority": "low", "submitted_at": "", "status": "succeeded"},
]


@pytest.fixture
def messy_csv(tmp_path):
    p = tmp_path / "messy.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        w.writeheader()
        w.writerows(ROWS)
    return str(p)


def test_loader_repairs_what_it_can_and_says_so(messy_csv):
    rep = load_trace(messy_csv)
    assert len(rep.rows) == 4 and len(rep.dropped) == 1
    by_id = {r.job_id: r for r in rep.rows}
    assert by_id["a2"].gpus == 4                      # 3 rounded up to 4
    unknown = [r for r in rep.rows if r.team == "unknown"][0]
    assert unknown.actual_minutes == 15               # -15 -> 15
    assert unknown.priority == "normal"               # 'urgent' -> normal
    assert unknown.est_minutes > 0                    # filled from the median
    assert rep.issues                                 # and all of it is reported


def test_identical_rows_share_an_idempotency_key(tmp_path):
    """No job_id column, so the key comes from the row's content. Two
    identical rows are one submission recorded twice."""
    path = tmp_path / "dupes.csv"
    rows = [{k: v for k, v in ROWS[0].items() if k != "job_id"} for _ in range(2)]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rep = load_trace(str(path))
    assert len({r.job_id for r in rep.rows}) == 1
    assert any("collapsed" in k for k in rep.issues)
    # ...and the escape hatch keeps them apart.
    kept = load_trace(str(path), keep_duplicates=True)
    assert len({r.job_id for r in kept.rows}) == 2


def test_timezone_offsets_are_normalised_before_deduplication(tmp_path):
    """The same submission written once as 18:01Z and once as 19:01+01:00
    is one job, not two."""
    path = tmp_path / "tz.csv"
    base = {k: v for k, v in ROWS[0].items() if k != "job_id"}
    rows = [{**base, "submitted_at": "2025-03-05T18:01:00Z"},
            {**base, "submitted_at": "2025-03-05T19:01:00+01:00"}]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rep = load_trace(str(path))
    assert len({r.job_id for r in rep.rows}) == 1


def test_a_job_too_big_for_any_node_is_rejected(tmp_path):
    """The largest node has 8 GPUs and a job runs on one node, so a 16-GPU
    request can never be placed. We reject it rather than silently shrink it."""
    path = tmp_path / "big.csv"
    rows = [{k: v for k, v in ROWS[0].items() if k != "job_id"}]
    rows[0]["gpus"] = "16"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rep = load_trace(str(path))
    assert rep.rows == [] and len(rep.dropped) == 1
    assert any("REJECTED" in k for k in rep.issues)


def test_times_become_offsets_from_the_first_submission(messy_csv):
    rep = load_trace(messy_csv)
    assert rep.rows[0].submitted_at == 0.0
    assert rep.rows[1].submitted_at == 300.0


def test_replay_produces_wait_percentiles_and_a_bill(tmp_path):
    path = str(tmp_path / "t.csv")
    synthesise(path, days=2, seed=3)
    rep = load_trace(path)
    res = run(rep, BrokerConfig(seed=7), "test")
    assert res.jobs > 0
    assert res.overall["p50"] >= 0
    assert res.cost["totals"]["cost"] > 0
    assert res.provider["nodes_launched"] > 0
    # Every team that ran anything shows up with a bill.
    assert all(r["total_cost"] >= 0 for r in res.per_team)


def test_cancelled_and_failed_rows_still_cost_money(tmp_path):
    """The clarification: failed and cancelled rows run to actual_minutes and
    count for cost and wait time."""
    path = str(tmp_path / "bad.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        w.writeheader()
        w.writerows([{**ROWS[0], "job_id": f"x{i}", "status": s,
                      "submitted_at": f"2026-11-02T0{i}:00:00Z"}
                     for i, s in enumerate(["failed", "cancelled"])])
    res = run(load_trace(path), BrokerConfig(seed=7), "t")
    assert res.cost["totals"]["cost"] > 0
    assert res.cost["totals"]["gpu_hours"] > 0
    assert res.jobs == 2          # both have a wait time


def test_percentile_helper():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 99) == 5
