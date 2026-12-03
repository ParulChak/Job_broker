"""Cost report (requirement 6).

WHERE THE MONEY GOES
A node is billed from launch to terminate, per second, minimum 10 minutes.
That bill splits three ways:

  busy      GPU-seconds a team's jobs actually occupied.
  idle      GPU-seconds on a node that was up but not fully used -- the
            boot time nobody could use, the gaps between jobs, the GPUs
            left free while a 2-GPU job sat on an 8-GPU box.
  wasted    whole nodes that never ran a single job: the 3% of launches
            that never came up, and nodes reaped before anything landed.

HOW WE ATTRIBUTE IT, AND WHY
Finance's actual question is "who is accountable", so every rupee has to
land on a team. Nothing goes to an unowned bucket.

  1. A node's cost is split across the teams that used it, in proportion to
     the GPU-seconds each team ran on it. A team that used an 8-GPU node
     alone for a 2-GPU job therefore pays for all eight GPUs. That is the
     point: the team that caused the node to exist pays for the shape of it,
     which is the only way the bill creates pressure to ask for the right
     size. Spreading one node's idle time across teams that never touched
     it would let the worst offender hide.

  2. Nodes that ran nothing (failed launches, reaped-empty) cannot be
     attributed that way -- no team touched them. These are a cost of
     running the service, so they are spread across all teams in proportion
     to total usage, and reported separately as `overhead` so the platform
     team can see the number and argue about it.

The report always shows `busy_cost`, `idle_cost` and `overhead_cost` apart,
so nobody has to take the attribution on trust.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .models import NODE_TYPES
from .store import Store

BILLING_MINIMUM = 600.0


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


@dataclass
class NodeBill:
    node_id: str
    type: str
    interruptible: bool
    billed_seconds: float
    cost: float
    gpu_seconds_capacity: float
    gpu_seconds_used: float

    @property
    def gpu_seconds_idle(self) -> float:
        return max(0.0, self.gpu_seconds_capacity - self.gpu_seconds_used)


def cost_report(store: Store, now: float, start: float = 0.0,
                end: float = math.inf, extra_usage: list[dict] | None = None) -> dict:
    """GPU-hours and cost per team over [start, end) of simulated time.

    `extra_usage` carries the *open* segments of jobs that are still running.
    The ledger only gets a row when a job ends, so without this a live report
    would show every in-flight node as pure unattributed waste.
    """
    end = min(end, now) if end != math.inf else now
    usage = list(store.usage_rows()) + list(extra_usage or [])
    node_rows = store.all_nodes_rows()

    # --- per-node: how much of its bill falls in the window -------------
    bills: dict[str, NodeBill] = {}
    for r in node_rows:
        launched = r["launched_at"]
        stopped = r["terminated_at"] if r["terminated_at"] is not None else now
        full_billed = stopped - launched
        if r["terminated_at"] is not None:
            full_billed = max(full_billed, BILLING_MINIMUM)
        if full_billed <= 0:
            continue
        # Prorate the bill (including any minimum-charge padding) by how much
        # of the node's life falls inside the window.
        live_overlap = _overlap(launched, max(stopped, launched + full_billed), start, end)
        if live_overlap <= 0:
            continue
        frac = live_overlap / full_billed
        billed = full_billed * frac
        price = NODE_TYPES[r["type"]]["price_per_hour"] * (0.35 if r["interruptible"] else 1.0)
        gpus = NODE_TYPES[r["type"]]["gpus"]
        bills[r["id"]] = NodeBill(
            node_id=r["id"], type=r["type"], interruptible=bool(r["interruptible"]),
            billed_seconds=billed, cost=billed / 3600.0 * price,
            gpu_seconds_capacity=billed * gpus, gpu_seconds_used=0.0,
        )

    # --- per-node, per-team GPU-seconds inside the window ---------------
    per_node_team: dict[str, dict[str, float]] = {}
    team_gpu_seconds: dict[str, float] = {}
    for u in usage:
        secs = _overlap(u["start_at"], u["end_at"], start, end)
        if secs <= 0:
            continue
        gs = secs * u["gpus"]
        per_node_team.setdefault(u["node_id"], {})
        per_node_team[u["node_id"]][u["team"]] = \
            per_node_team[u["node_id"]].get(u["team"], 0.0) + gs
        team_gpu_seconds[u["team"]] = team_gpu_seconds.get(u["team"], 0.0) + gs
        if u["node_id"] in bills:
            bills[u["node_id"]].gpu_seconds_used += gs

    teams = sorted(set(team_gpu_seconds) | {u["team"] for u in usage})
    acc = {t: {"busy_cost": 0.0, "idle_cost": 0.0, "overhead_cost": 0.0,
               "gpu_hours": 0.0, "idle_gpu_hours": 0.0} for t in teams}

    overhead_cost = 0.0
    overhead_gpu_hours = 0.0
    for nid, bill in bills.items():
        shares = per_node_team.get(nid, {})
        total = sum(shares.values())
        if total <= 0:
            overhead_cost += bill.cost
            overhead_gpu_hours += bill.gpu_seconds_capacity / 3600.0
            continue
        busy_fraction = min(1.0, bill.gpu_seconds_used / bill.gpu_seconds_capacity) \
            if bill.gpu_seconds_capacity > 0 else 0.0
        for team, gs in shares.items():
            w = gs / total
            acc[team]["busy_cost"] += bill.cost * busy_fraction * w
            acc[team]["idle_cost"] += bill.cost * (1 - busy_fraction) * w
            acc[team]["gpu_hours"] += gs / 3600.0
            acc[team]["idle_gpu_hours"] += bill.gpu_seconds_idle * w / 3600.0

    # Spread whole-node waste across teams by usage.
    total_used = sum(team_gpu_seconds.values())
    for team in teams:
        w = (team_gpu_seconds.get(team, 0.0) / total_used) if total_used > 0 else \
            (1.0 / len(teams) if teams else 0.0)
        acc[team]["overhead_cost"] = overhead_cost * w

    rows = []
    for team in teams:
        a = acc[team]
        total_cost = a["busy_cost"] + a["idle_cost"] + a["overhead_cost"]
        rows.append({
            "team": team,
            "gpu_hours": round(a["gpu_hours"], 3),
            "idle_gpu_hours": round(a["idle_gpu_hours"], 3),
            "busy_cost": round(a["busy_cost"], 2),
            "idle_cost": round(a["idle_cost"], 2),
            "overhead_cost": round(a["overhead_cost"], 2),
            "total_cost": round(total_cost, 2),
        })
    rows.sort(key=lambda r: -r["total_cost"])

    grand = sum(r["total_cost"] for r in rows)
    all_cost = sum(b.cost for b in bills.values())
    return {
        "window": {"start": start, "end": end},
        "teams": rows,
        "totals": {
            "cost": round(grand, 2),
            "provider_bill": round(all_cost, 2),
            "gpu_hours": round(sum(r["gpu_hours"] for r in rows), 3),
            "idle_gpu_hours": round(sum(r["idle_gpu_hours"] for r in rows), 3),
            "overhead_cost": round(overhead_cost, 2),
            "idle_share_of_bill": round(
                (sum(r["idle_cost"] for r in rows) + overhead_cost) / all_cost, 3
            ) if all_cost > 0 else 0.0,
            "nodes_billed": len(bills),
        },
    }
