"""Trace replay (requirement 8).

    python -m broker.replay data/01a_trace.csv
    python -m broker.replay data/01a_trace.csv --compare fifo_priority
    python -m broker.replay data/01a_trace.csv --sweep

Submissions are delivered as events at their trace times, so the broker sees
the week unfold exactly as it would live -- it never gets to look ahead. The
scheduler is given `est_minutes` only; `actual_minutes` is handed to the
simulator, which is what ends the job. Rows whose outcome is `failed` or
`cancelled` still run for their actual duration and still cost money, as the
clarifications require.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass

from .broker import Broker
from .config import BrokerConfig
from .cost import cost_report
from .models import JobState
from .store import Store
from .trace import TraceReport, load_trace

PCTS = (50, 90, 95, 99)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


@dataclass
class ReplayResult:
    label: str
    config: dict
    jobs: int
    per_team: list[dict]
    overall: dict
    cost: dict
    provider: dict

    def table(self) -> str:
        w = f"{'team':<14}{'jobs':>6}{'p50':>9}{'p90':>9}{'p95':>9}{'p99':>9}" \
            f"{'max':>9}{'>10m':>8}{'gpu-h':>9}{'$':>10}"
        lines = [w, "-" * len(w)]
        for r in self.per_team:
            lines.append(
                f"{r['team']:<14}{r['jobs']:>6}{r['p50']:>9.1f}{r['p90']:>9.1f}"
                f"{r['p95']:>9.1f}{r['p99']:>9.1f}{r['max']:>9.1f}"
                f"{r['pct_over_10m']:>7.0f}%{r['gpu_hours']:>9.1f}"
                f"{r['total_cost']:>10.2f}")
        o = self.overall
        lines.append("-" * len(w))
        lines.append(
            f"{'ALL':<14}{self.jobs:>6}{o['p50']:>9.1f}{o['p90']:>9.1f}"
            f"{o['p95']:>9.1f}{o['p99']:>9.1f}{o['max']:>9.1f}"
            f"{o['pct_over_10m']:>7.0f}%"
            f"{self.cost['totals']['gpu_hours']:>9.1f}"
            f"{self.cost['totals']['cost']:>10.2f}")
        lines.append(
            f"\nwait times are MINUTES from submission to start. "
            f"idle+waste = {self.cost['totals']['idle_share_of_bill']*100:.0f}% "
            f"of the ${self.cost['totals']['provider_bill']:.2f} provider bill; "
            f"{self.provider['nodes_launched']} nodes launched, "
            f"{self.provider['launch_rejections']} launches refused, "
            f"{self.provider['dead_launches']} never came up.")
        return "\n".join(lines)


def run(report: TraceReport, cfg: BrokerConfig, label: str) -> ReplayResult:
    broker = Broker(Store(":memory:"), cfg)
    for row in report.rows:
        broker.events.push(row.submitted_at, "submit", {
            "team": row.team, "gpus": row.gpus, "est_minutes": row.est_minutes,
            "priority": row.priority, "idempotency_key": row.job_id,
            "actual_minutes": row.actual_minutes,
            # The simulator ends the job in this state at actual_minutes. A
            # cancelled row therefore occupies its GPUs for its full actual
            # duration and is billed for them, per the clarifications.
            "outcome": row.outcome,
            "submitted_at": row.submitted_at,
        })
    broker.events.push(0.0, "tick")
    broker.drain()

    waits: dict[str, list[float]] = {}
    for j in broker.jobs.values():
        if j.wait_seconds is not None:
            waits.setdefault(j.team, []).append(j.wait_seconds / 60.0)
    all_waits = [w for v in waits.values() for w in v]

    cost = cost_report(broker.store, broker.clock.now())
    cost_by_team = {r["team"]: r for r in cost["teams"]}

    per_team = []
    for team in sorted(waits):
        v = waits[team]
        c = cost_by_team.get(team, {})
        per_team.append({
            "team": team, "jobs": len(v),
            **{f"p{p}": round(percentile(v, p), 2) for p in PCTS},
            "max": round(max(v), 2), "mean": round(statistics.fmean(v), 2),
            "pct_over_10m": round(100 * sum(1 for x in v if x > 10) / len(v), 1),
            "gpu_hours": c.get("gpu_hours", 0.0),
            "total_cost": c.get("total_cost", 0.0),
        })
    per_team.sort(key=lambda r: -r["jobs"])

    overall = {**{f"p{p}": round(percentile(all_waits, p), 2) for p in PCTS},
               "max": round(max(all_waits), 2) if all_waits else 0.0,
               "mean": round(statistics.fmean(all_waits), 2) if all_waits else 0.0,
               "pct_over_10m": round(
                   100 * sum(1 for x in all_waits if x > 10) / len(all_waits), 1)
               if all_waits else 0.0}

    states = {}
    for j in broker.jobs.values():
        states[j.state.value] = states.get(j.state.value, 0) + 1

    return ReplayResult(
        label=label, config=cfg.to_dict(), jobs=len(all_waits),
        per_team=per_team, overall=overall, cost=cost,
        provider={
            "nodes_launched": len(broker.nodes),
            "launch_attempts": broker.provider.launch_attempts,
            "launch_rejections": broker.provider.launch_rejections,
            "dead_launches": sum(1 for n in broker.nodes.values()
                                 if n.state.value == "failed"),
            "jobs_created": len(broker.jobs),
            "rows_submitted": len(report.rows),
            "job_states": states,
            "sim_hours": round(broker.clock.now() / 3600, 1),
            "requeued_after_interruption": sum(j.restarts for j in broker.jobs.values()),
        },
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay a submission trace.")
    ap.add_argument("trace", help="path to the CSV")
    ap.add_argument("--policy", default="fair_share")
    ap.add_argument("--compare", default="fifo_priority",
                    help="second policy to run for comparison ('none' to skip)")
    ap.add_argument("--idle-minutes", type=float,
                    default=BrokerConfig().idle_minutes,
                    help="idle reaper threshold; defaults to the service default")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--multi-tenant", action="store_true",
                    help="allow two teams on one node (breaks Security's rule)")
    ap.add_argument("--interruptible", action="store_true",
                    help="allow 35%%-price interruptible nodes")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="treat identical rows as separate jobs instead of "
                         "collapsing them through the idempotency key")
    ap.add_argument("--sweep", action="store_true",
                    help="run the full matrix used in ANALYSIS.md")
    ap.add_argument("--json", help="write raw results here")
    args = ap.parse_args(argv)

    report = load_trace(args.trace, keep_duplicates=args.keep_duplicates)
    print("=" * 78)
    print("DATA QUALITY")
    print("=" * 78)
    print(report.render())
    print()

    def cfg_for(policy, **kw) -> BrokerConfig:
        base = dict(policy=policy, idle_minutes=args.idle_minutes, seed=args.seed,
                    single_tenant=not args.multi_tenant,
                    use_interruptible=args.interruptible)
        base.update(kw)
        return BrokerConfig(**base)

    runs: list[ReplayResult] = []
    if args.sweep:
        matrix = [
            ("fair_share, single-tenant", cfg_for("fair_share")),
            ("fifo_priority, single-tenant", cfg_for("fifo_priority")),
            ("fair_share, MULTI-tenant", cfg_for("fair_share", single_tenant=False)),
            ("fair_share, idle reaper 8m", cfg_for("fair_share", idle_minutes=8)),
            ("fair_share, idle reaper 20m", cfg_for("fair_share", idle_minutes=20)),
            ("fair_share, interruptible on", cfg_for("fair_share", use_interruptible=True)),
        ]
    else:
        matrix = [(f"{args.policy}", cfg_for(args.policy))]
        if args.compare and args.compare != "none":
            matrix.append((f"{args.compare}", cfg_for(args.compare)))

    for label, cfg in matrix:
        res = run(report, cfg, label)
        runs.append(res)
        print("=" * 78)
        print(label.upper())
        print("=" * 78)
        print(res.table())
        print()

    if len(runs) > 1:
        print("=" * 78)
        print("COMPARISON (vs. first run)")
        print("=" * 78)
        base = runs[0]
        hdr = f"{'run':<34}{'p50':>8}{'p90':>8}{'p95':>8}{'$ total':>11}{'idle %':>9}"
        print(hdr)
        print("-" * len(hdr))
        for r in runs:
            print(f"{r.label:<34}{r.overall['p50']:>8.1f}{r.overall['p90']:>8.1f}"
                  f"{r.overall['p95']:>8.1f}{r.cost['totals']['cost']:>11.2f}"
                  f"{r.cost['totals']['idle_share_of_bill']*100:>8.0f}%")
        print("-" * len(hdr))
        for r in runs[1:]:
            dp90 = r.overall["p90"] - base.overall["p90"]
            dc = r.cost["totals"]["cost"] - base.cost["totals"]["cost"]
            pct = (dc / base.cost["totals"]["cost"] * 100) if base.cost["totals"]["cost"] else 0
            print(f"{r.label:<34} p90 {dp90:+.1f} min   cost {dc:+.2f} ({pct:+.1f}%)")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump([{"label": r.label, "config": r.config, "jobs": r.jobs,
                        "per_team": r.per_team, "overall": r.overall,
                        "cost": r.cost, "provider": r.provider} for r in runs],
                      fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
