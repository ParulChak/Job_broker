"""SQLite persistence (requirement 7: restart safety).

Design decision: we persist *facts*, not *timers*.

Rows record what is true -- this job is running on that node, this node was
launched at t=4210 and the provider said it would be ready at t=4530. The
in-memory event queue is thrown away on shutdown and rebuilt from those
facts on startup. That means there is exactly one source of truth and no
risk of the queue and the state disagreeing after a crash.

Writes are write-through: every state transition hits the DB inside the
same call that changes memory. Replay mode uses an in-memory DB so the
trace is not slowed down by disk, and so a replay never clobbers the
service's real state.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from .models import Job, JobState, Node, NodeState, Priority

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    est_minutes REAL NOT NULL,
    priority TEXT NOT NULL,
    state TEXT NOT NULL,
    submitted_at REAL NOT NULL,
    started_at REAL,
    ended_at REAL,
    node_id TEXT,
    actual_minutes REAL,
    outcome TEXT,
    restarts INTEGER DEFAULT 0,
    note TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS jobs_team ON jobs(team);

CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    interruptible INTEGER NOT NULL,
    state TEXT NOT NULL,
    launched_at REAL NOT NULL,
    ready_at REAL,
    terminated_at REAL,
    tenant TEXT,
    idle_since REAL,
    interrupt_at REAL,
    planned_ready_at REAL,
    planned_fails_at REAL
);

-- Append-only record of every GPU-second a job spent on a node. This is
-- what the cost report is built from; it survives node termination so the
-- bill for a window can be recomputed long after the nodes are gone.
CREATE TABLE IF NOT EXISTS usage (
    job_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    start_at REAL NOT NULL,
    end_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_node ON usage(node_id);

CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str = "broker.db") -> None:
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- jobs -------------------------------------------------------------
    def save_job(self, job: Job) -> None:
        self.conn.execute(
            """INSERT INTO jobs (id, idempotency_key, team, gpus, est_minutes, priority,
                   state, submitted_at, started_at, ended_at, node_id, actual_minutes,
                   outcome, restarts, note)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                   state=excluded.state, started_at=excluded.started_at,
                   ended_at=excluded.ended_at, node_id=excluded.node_id,
                   restarts=excluded.restarts, note=excluded.note""",
            (job.id, job.idempotency_key, job.team, job.gpus, job.est_minutes,
             job.priority.value, job.state.value, job.submitted_at, job.started_at,
             job.ended_at, job.node_id, job.actual_minutes, job.outcome,
             job.restarts, job.note),
        )
        self.conn.commit()

    def job_by_key(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT id FROM jobs WHERE idempotency_key = ?", (key,)
        ).fetchone()
        return row["id"] if row else None

    def load_jobs(self) -> dict[str, Job]:
        out: dict[str, Job] = {}
        for r in self.conn.execute("SELECT * FROM jobs"):
            out[r["id"]] = Job(
                id=r["id"], idempotency_key=r["idempotency_key"], team=r["team"],
                gpus=r["gpus"], est_minutes=r["est_minutes"],
                priority=Priority(r["priority"]), state=JobState(r["state"]),
                submitted_at=r["submitted_at"], started_at=r["started_at"],
                ended_at=r["ended_at"], node_id=r["node_id"],
                actual_minutes=r["actual_minutes"], outcome=r["outcome"] or "succeeded",
                restarts=r["restarts"] or 0, note=r["note"] or "",
            )
        return out

    # -- nodes ------------------------------------------------------------
    def save_node(self, node: Node, planned_ready_at=None, planned_fails_at=None) -> None:
        self.conn.execute(
            """INSERT INTO nodes (id, type, interruptible, state, launched_at, ready_at,
                   terminated_at, tenant, idle_since, interrupt_at,
                   planned_ready_at, planned_fails_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                   state=excluded.state, ready_at=excluded.ready_at,
                   terminated_at=excluded.terminated_at, tenant=excluded.tenant,
                   idle_since=excluded.idle_since, interrupt_at=excluded.interrupt_at""",
            (node.id, node.type, int(node.interruptible), node.state.value,
             node.launched_at, node.ready_at, node.terminated_at, node.tenant,
             node.idle_since, node.interrupt_at, planned_ready_at, planned_fails_at),
        )
        self.conn.commit()

    def load_nodes(self) -> tuple[dict[str, Node], dict[str, dict]]:
        nodes: dict[str, Node] = {}
        plans: dict[str, dict] = {}
        for r in self.conn.execute("SELECT * FROM nodes"):
            nodes[r["id"]] = Node(
                id=r["id"], type=r["type"], interruptible=bool(r["interruptible"]),
                state=NodeState(r["state"]), launched_at=r["launched_at"],
                ready_at=r["ready_at"], terminated_at=r["terminated_at"],
                tenant=r["tenant"], idle_since=r["idle_since"],
                interrupt_at=r["interrupt_at"],
            )
            plans[r["id"]] = {
                "ready_at": r["planned_ready_at"], "fails_at": r["planned_fails_at"]
            }
        return nodes, plans

    # -- usage ledger -----------------------------------------------------
    def add_usage(self, job_id: str, node_id: str, team: str, gpus: int,
                  start_at: float, end_at: float) -> None:
        self.conn.execute(
            "INSERT INTO usage (job_id, node_id, team, gpus, start_at, end_at) VALUES (?,?,?,?,?,?)",
            (job_id, node_id, team, gpus, start_at, end_at),
        )
        self.conn.commit()

    def usage_rows(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM usage"))

    def all_nodes_rows(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM nodes"))

    # -- meta -------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO meta (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (key, json.dumps(value)),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
        return json.loads(row["v"]) if row else default
