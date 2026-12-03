"""HTTP API (requirement 9) + the front end's data source.

The broker is single-threaded by design, so every request takes one lock
and the background ticker takes the same one. That is the whole concurrency
story, and it is deliberate: a scheduler whose ordering depends on thread
interleaving is not one you can reason about or test.

Time is simulated. `speed` is how many simulated seconds pass per real
second (default 60, so a minute of cluster time per second of watching).
POST /admin/speed changes it; POST /admin/advance jumps forward by hand,
which is what the tests use.

Endpoints
    POST   /jobs                      submit (idempotency key honoured)
    GET    /jobs                      list, ?state= &team= &limit=
    GET    /jobs/{id}                 one job
    POST   /jobs/{id}/cancel          cancel queued or running
    POST   /jobs/{id}/complete        report completion externally
    GET    /queue                     queued jobs in scheduling order
    GET    /nodes                     nodes, ?all=true for terminated ones
    GET    /cost?start=&end=          cost + GPU-hours per team
    GET    /state                     everything the UI needs, one call
    GET    /config  POST /config      read / change policy, idle minutes, ...
    POST   /admin/advance             advance simulated time by N minutes
    POST   /admin/speed               set simulated-seconds-per-real-second
    GET    /healthz
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .broker import Broker
from .clock import MINUTE, SimClock
from .config import BrokerConfig
from .cost import cost_report
from .models import VALID_GPU_REQUESTS, JobState

def _open_usage(b) -> list[dict]:
    """In-flight job segments, so a live cost report is not all 'waste'."""
    now = b.clock.now()
    return [{"job_id": j.id, "node_id": j.node_id, "team": j.team,
             "gpus": j.gpus, "start_at": j.started_at, "end_at": now}
            for j in b.jobs.values()
            if j.state is JobState.RUNNING and j.started_at is not None
            and j.node_id is not None]
from .store import Store

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class SubmitBody(BaseModel):
    team: str = Field(min_length=1)
    gpus: int
    est_minutes: float = Field(gt=0)
    priority: str = "normal"
    idempotency_key: str | None = None
    actual_minutes: float | None = Field(
        default=None,
        description="Optional: how long the simulator should actually run it. "
                    "Defaults to est_minutes.")


class ConfigBody(BaseModel):
    policy: str | None = None
    idle_minutes: float | None = None
    single_tenant: bool | None = None
    use_interruptible: bool | None = None


class Service:
    """Owns the broker, its lock, and the background ticker thread."""

    def __init__(self, db_path: str, cfg: BrokerConfig, speed: float) -> None:
        self.lock = threading.RLock()
        self.store = Store(db_path)
        self.broker = Broker(self.store, cfg, SimClock(speed=speed))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        """Advance simulated time in step with real time. No sim sleeps:
        the 0.1s here is the *real* poll interval of the driver, not a
        delay inside the simulation."""
        while not self._stop.wait(0.1):
            with self.lock:
                target = self.broker.clock.wall_target()
                if target > self.broker.clock.now():
                    self.broker.run_until(target)

    def advance(self, minutes: float) -> float:
        with self.lock:
            self.broker.run_until(self.broker.clock.now() + minutes * MINUTE)
            self.broker.clock.reanchor()
            return self.broker.clock.now()


def create_app(db_path: str | None = None, cfg: BrokerConfig | None = None,
               speed: float | None = None, start_ticker: bool = True) -> FastAPI:
    db_path = db_path or os.environ.get("BROKER_DB", "broker.db")
    speed = speed if speed is not None else float(os.environ.get("BROKER_SPEED", "60"))
    svc = Service(db_path, cfg or BrokerConfig(), speed)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_ticker:
            svc.start()
        yield
        svc.stop()

    app = FastAPI(title="Northwind Job Broker", version="1.0", lifespan=lifespan)
    app.state.svc = svc

    def B() -> Broker:
        return svc.broker

    # ---------------------------------------------------------------- jobs
    @app.post("/jobs", status_code=201)
    def submit(body: SubmitBody):
        if body.gpus not in VALID_GPU_REQUESTS:
            raise HTTPException(400, f"gpus must be one of {VALID_GPU_REQUESTS}")
        if body.priority not in ("low", "normal", "high"):
            raise HTTPException(400, "priority must be low, normal or high")
        with svc.lock:
            try:
                job, created = B().submit(
                    team=body.team, gpus=body.gpus, est_minutes=body.est_minutes,
                    priority=body.priority, idempotency_key=body.idempotency_key,
                    actual_minutes=body.actual_minutes)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        # Replaying a key returns the original job, and says so, rather than
        # pretending a second job was created.
        return {"created": created, "job": job.to_dict()}

    @app.get("/jobs")
    def list_jobs(state: str | None = None, team: str | None = None,
                  limit: int = Query(200, le=2000)):
        with svc.lock:
            jobs = list(B().jobs.values())
        if state:
            jobs = [j for j in jobs if j.state.value == state]
        if team:
            jobs = [j for j in jobs if j.team == team]
        jobs.sort(key=lambda j: j.submitted_at, reverse=True)
        return {"jobs": [j.to_dict() for j in jobs[:limit]], "count": len(jobs)}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        with svc.lock:
            job = B().jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job.to_dict()

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        with svc.lock:
            if job_id not in B().jobs:
                raise HTTPException(404, "no such job")
            return B().cancel(job_id).to_dict()

    @app.post("/jobs/{job_id}/complete")
    def complete(job_id: str, outcome: str = Body("succeeded", embed=True)):
        with svc.lock:
            if job_id not in B().jobs:
                raise HTTPException(404, "no such job")
            return B().complete(job_id, outcome).to_dict()

    # ------------------------------------------------------- queue / nodes
    @app.get("/queue")
    def queue():
        with svc.lock:
            now = B().clock.now()
            ordered = B().ordered_queue()
            return {"now": now,
                    "jobs": [{**j.to_dict(),
                              "waiting_minutes": round((now - j.submitted_at) / 60, 1)}
                             for j in ordered]}

    @app.get("/nodes")
    def nodes(all: bool = False):
        with svc.lock:
            now = B().clock.now()
            ns = list(B().nodes.values()) if all else B().live_nodes()
            return {"now": now,
                    "nodes": [n.to_dict(B().jobs, now) for n in
                              sorted(ns, key=lambda n: n.launched_at)]}

    @app.get("/cost")
    def cost(start: float = 0.0, end: float | None = None):
        with svc.lock:
            now = B().clock.now()
            return cost_report(B().store, now, start,
                               end if end is not None else float("inf"),
                               extra_usage=_open_usage(B()))

    # ------------------------------------------------------------ the page
    @app.get("/state")
    def state():
        """One call for the UI: queue, nodes, cost, counters and recent log."""
        with svc.lock:
            b = B()
            now = b.clock.now()
            counts = {s.value: 0 for s in JobState}
            for j in b.jobs.values():
                counts[j.state.value] += 1
            live = b.live_nodes()
            gpus_total = sum(n.gpus_total for n in live)
            gpus_free = sum(n.free_gpus(b.jobs) for n in live
                            if n.state.value == "ready")
            return {
                "now": now,
                "speed": b.clock.speed,
                "config": b.cfg.to_dict(),
                "counts": counts,
                "capacity": {"nodes_live": len(live), "max_nodes": b.cfg.max_nodes,
                             "gpus_total": gpus_total, "gpus_free": gpus_free,
                             "gpus_busy": gpus_total - gpus_free},
                "provider": {
                    "regime": b.provider.capacity_regime(now),
                    "launch_attempts": b.provider.launch_attempts,
                    "launch_rejections": b.provider.launch_rejections,
                },
                "queue": [{**j.to_dict(),
                           "waiting_minutes": round((now - j.submitted_at) / 60, 1)}
                          for j in b.ordered_queue()],
                "nodes": [n.to_dict(b.jobs, now) for n in
                          sorted(live, key=lambda n: n.launched_at)],
                "running": [j.to_dict() for j in b.jobs.values()
                            if j.state is JobState.RUNNING],
                "cost": cost_report(b.store, now, extra_usage=_open_usage(b)),
                "log": b.log[-40:][::-1],
            }

    # ------------------------------------------------------------- control
    @app.get("/config")
    def get_config():
        with svc.lock:
            return B().cfg.to_dict()

    @app.post("/config")
    def set_config(body: ConfigBody):
        with svc.lock:
            b = B()
            if body.policy is not None:
                from .scheduler import make_policy
                try:
                    b.policy = make_policy(body.policy)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
                b.cfg.policy = body.policy
            if body.idle_minutes is not None:
                if body.idle_minutes < 0:
                    raise HTTPException(400, "idle_minutes must be >= 0")
                b.cfg.idle_minutes = body.idle_minutes
            if body.single_tenant is not None:
                b.cfg.single_tenant = body.single_tenant
            if body.use_interruptible is not None:
                b.cfg.use_interruptible = body.use_interruptible
            b.store.set_meta("config", b.cfg.to_dict())
            return b.cfg.to_dict()

    @app.post("/admin/advance")
    def advance(minutes: float = Body(10.0, embed=True)):
        return {"now": svc.advance(minutes)}

    @app.post("/admin/speed")
    def set_speed(speed: float = Body(60.0, embed=True)):
        with svc.lock:
            B().clock.speed = max(0.0, speed)
            B().clock.reanchor()
            return {"speed": B().clock.speed}

    @app.get("/healthz")
    def healthz():
        with svc.lock:
            return {"ok": True, "sim_now": B().clock.now()}

    # ------------------------------------------------------------ frontend
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
