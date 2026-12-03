"""Loading the synthetic trace.

The brief says the data is "deliberately imperfect, like real data: decide
how to handle any problems you find and say how." So this loader is
defensive, and every decision it makes is counted and reported rather than
applied silently -- `replay` prints the data-quality table before any
results, because a result computed over quietly-dropped rows is a lie.

Column names are matched by alias, because a real trace never uses the
exact names you expected.

Repair rules, in short:
  missing/garbage team            -> "unknown" (kept; the cost report needs
                                     a bucket for it, and dropping rows
                                     would silently shrink the bill)
  gpus not in {1,2,4,8}           -> rounded UP to the next valid size,
                                     because that is what a real scheduler
                                     would have to place. 0/negative -> 1.
  missing est_minutes             -> median of the valid ones
  missing actual_minutes          -> est_minutes (we have nothing better)
  negative durations              -> absolute value
  unparseable submitted_at        -> row DROPPED. Without a submission time
                                     there is no wait time and no place in
                                     the queue; this is the one thing we
                                     cannot invent.
  gpus larger than the biggest    -> REJECTED. A job runs on one node and
  node (8)                           the largest node has 8 GPUs, so this
                                     can never be placed. The API would
                                     answer 400; the loader counts it and
                                     leaves it out rather than quietly
                                     shrinking it to 8 and reporting a wait
                                     time for work that could not run.
  unknown priority                -> "normal"

DUPLICATE SUBMISSIONS
This trace has no job_id column, so the idempotency key is derived from the
row's content: the UTC-normalised timestamp plus team, GPUs, estimate,
actual, priority and outcome. Two rows identical in all of those are treated
as *one* submission recorded twice -- which is exactly what requirement 1
asks the broker to collapse, and exactly what a client retrying after a
timeout produces.

Normalising to UTC first matters: one pair in this trace is the same
submission written once as `18:01:00Z` and once as `19:01:00+01:00`. On the
raw strings they look like two jobs; in UTC they are one.

The judgement call is in the 06:10-06:15 burst, where ~200 near-identical
1-GPU jobs arrive within five minutes. A handful of those share a timestamp
AND a duration, and collapsing them may merge two genuinely distinct jobs.
I collapse them anyway, because a broker cannot tell the difference either
-- that is the whole reason the client is asked to supply the key. Pass
`--keep-duplicates` to the replay to treat every row as its own job and see
what it costs.
"""
from __future__ import annotations

import csv
import hashlib
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

VALID_GPUS = (1, 2, 4, 8)

ALIASES = {
    "job_id": ("job_id", "id", "jobid", "job"),
    "team": ("team", "team_id", "group", "owner"),
    "gpus": ("gpus", "gpus_needed", "gpu", "num_gpus", "gpu_count"),
    "est_minutes": ("est_minutes", "estimated_minutes", "estimate_minutes",
                    "est_duration_min", "estimated_duration_minutes", "est_min"),
    "actual_minutes": ("actual_minutes", "actual_duration_minutes", "actual_min",
                       "runtime_minutes", "actual"),
    "priority": ("priority", "prio", "class"),
    "submitted_at": ("submitted_at", "submit_time", "submitted", "timestamp",
                     "created_at", "arrival", "arrival_time", "t"),
    "outcome": ("outcome", "status", "final_state", "result", "state"),
}


@dataclass
class TraceRow:
    job_id: str
    team: str
    gpus: int
    est_minutes: float
    actual_minutes: float
    priority: str
    submitted_at: float          # simulated seconds from trace start
    outcome: str                 # succeeded | failed | cancelled
    raw_submitted: str = ""


@dataclass
class TraceReport:
    rows: list[TraceRow] = field(default_factory=list)
    issues: Counter = field(default_factory=Counter)
    columns: dict = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    t0: datetime | None = None
    span_hours: float = 0.0

    def render(self) -> str:
        lines = [f"rows kept: {len(self.rows)}   dropped: {len(self.dropped)}"]
        if self.t0:
            lines.append(f"trace starts: {self.t0.isoformat()}   spans "
                         f"{self.span_hours:.1f}h")
        if self.issues:
            lines.append("repairs applied:")
            for k, v in sorted(self.issues.items(), key=lambda kv: -kv[1]):
                lines.append(f"  {v:>6}  {k}")
        return "\n".join(lines)


def _pick(header: list[str], logical: str) -> str | None:
    lower = {h.strip().lower(): h for h in header}
    for alias in ALIASES[logical]:
        if alias in lower:
            return lower[alias]
    # last resort: substring match
    for alias in ALIASES[logical]:
        for h in lower:
            if alias in h:
                return lower[h]
    return None


def _parse_time(value: str) -> datetime | float | None:
    v = (value or "").strip()
    if not v:
        return None
    # plain number -> treat as seconds or minutes offset (decided by caller)
    try:
        return float(v)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S%z",
                "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%SZ",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M"):
        try:
            dt = datetime.strptime(v, fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:   # ISO-8601 with fractional seconds etc.
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _round_up_gpus(n: float) -> int:
    """Round up to a legal size. Returns 0 if no node is big enough."""
    for v in VALID_GPUS:
        if n <= v:
            return v
    return 0


def load_trace(path: str, keep_duplicates: bool = False) -> TraceReport:
    rep = TraceReport()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(8192)
        fh.seek(0)
        try:                      # tolerate tab- or semicolon-separated files
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(fh, dialect=dialect)
        header = reader.fieldnames or []
        cols = {k: _pick(header, k) for k in ALIASES}
        rep.columns = dict(cols)
        raw = list(reader)

    if cols["submitted_at"] is None:
        raise SystemExit(f"trace has no recognisable submission-time column; "
                         f"saw {header}")

    # pass 1: parse times, gather valid estimates for the median fallback
    parsed: list[tuple[dict, object]] = []
    ests: list[float] = []
    for r in raw:
        t = _parse_time(r.get(cols["submitted_at"], ""))
        if t is None:
            rep.issues["dropped: unparseable submitted_at"] += 1
            rep.dropped.append(str(r))
            continue
        parsed.append((r, t))
        if cols["est_minutes"]:
            try:
                e = float(r.get(cols["est_minutes"]) or "")
                if e > 0:
                    ests.append(e)
            except ValueError:
                pass
    median_est = statistics.median(ests) if ests else 30.0

    datetimes = [t for _, t in parsed if isinstance(t, datetime)]
    base_dt = min(datetimes) if datetimes else None
    numeric = [t for _, t in parsed if isinstance(t, float)]
    base_num = min(numeric) if numeric else 0.0
    rep.t0 = base_dt

    seen_ids: Counter = Counter()
    for idx, (r, t) in enumerate(parsed):
        if isinstance(t, datetime):
            submitted = (t - base_dt).total_seconds()
        else:
            # Bare numbers: assume seconds if the spread looks like a week in
            # seconds, otherwise minutes. Recorded as an assumption.
            submitted = (t - base_num)
            if numeric and (max(numeric) - base_num) < 20000:
                submitted *= 60.0
                rep.issues["assumed bare numeric times are MINUTES"] += 1

        team = (r.get(cols["team"]) or "").strip() if cols["team"] else ""
        if not team:
            team = "unknown"
            rep.issues["missing team -> 'unknown'"] += 1

        gpus_raw = (r.get(cols["gpus"]) or "").strip() if cols["gpus"] else ""
        try:
            g = float(gpus_raw)
        except ValueError:
            g = 1.0
            rep.issues["unparseable gpus -> 1"] += 1
        if g <= 0:
            g = 1.0
            rep.issues["gpus <= 0 -> 1"] += 1
        gpus = _round_up_gpus(g)
        if gpus == 0:
            rep.issues[f"REJECTED: gpus {gpus_raw!r} exceeds the largest node (8)"] += 1
            rep.dropped.append(str(r))
            continue
        if gpus != g:
            rep.issues[f"gpus {gpus_raw!r} not in {VALID_GPUS} -> rounded up"] += 1

        def _num(logical: str, fallback: float, label: str) -> float:
            col = cols[logical]
            if not col:
                return fallback
            v = (r.get(col) or "").strip()
            if not v:
                rep.issues[f"missing {logical} -> {label}"] += 1
                return fallback
            try:
                x = float(v)
            except ValueError:
                rep.issues[f"unparseable {logical} -> {label}"] += 1
                return fallback
            if x < 0:
                rep.issues[f"negative {logical} -> abs()"] += 1
                x = abs(x)
            if x == 0:
                rep.issues[f"zero {logical} -> 1 minute"] += 1
                x = 1.0
            return x

        est = _num("est_minutes", median_est, f"median {median_est:.0f}m")
        actual = _num("actual_minutes", est, "estimate")

        prio = ((r.get(cols["priority"]) or "").strip().lower()
                if cols["priority"] else "normal")
        if prio not in ("low", "normal", "high"):
            if prio:
                rep.issues[f"unknown priority {prio!r} -> normal"] += 1
            prio = "normal"

        outcome = ((r.get(cols["outcome"]) or "").strip().lower()
                   if cols["outcome"] else "succeeded")
        if outcome not in ("succeeded", "failed", "cancelled"):
            outcome = {"success": "succeeded", "ok": "succeeded", "done": "succeeded",
                       "error": "failed", "cancel": "cancelled",
                       "killed": "cancelled"}.get(outcome, "succeeded")

        # Idempotency key. If the trace carries ids, use them; otherwise
        # derive one from the row's content so that a submission recorded
        # twice collapses to one job (requirement 1).
        jid = (r.get(cols["job_id"]) or "").strip() if cols["job_id"] else ""
        if not jid:
            fingerprint = "|".join(str(x) for x in
                                   (round(submitted, 3), team, gpus, est, actual,
                                    prio, outcome))
            jid = "t-" + hashlib.sha1(fingerprint.encode()).hexdigest()[:12]
        seen_ids[jid] += 1
        if seen_ids[jid] > 1:
            if keep_duplicates:
                rep.issues["duplicate row -> kept as a separate job"] += 1
                jid = f"{jid}#{seen_ids[jid]}"
            else:
                rep.issues["duplicate row -> collapsed by idempotency key"] += 1

        rep.rows.append(TraceRow(
            job_id=jid, team=team, gpus=gpus, est_minutes=est,
            actual_minutes=actual, priority=prio, submitted_at=submitted,
            outcome=outcome,
            raw_submitted=str(r.get(cols["submitted_at"], "")),
        ))

    rep.rows.sort(key=lambda x: x.submitted_at)
    if rep.rows:
        rep.span_hours = (rep.rows[-1].submitted_at - rep.rows[0].submitted_at) / 3600.0
    return rep


def synthesise(path: str, days: int = 7, seed: int = 11) -> None:
    """Write a stand-in trace with the same shape, including the same kinds
    of defects, so the pipeline can be exercised before the real file lands."""
    import random
    rng = random.Random(seed)
    teams = ["vision", "nlp", "speech", "forecasting"]
    weights = [0.42, 0.28, 0.18, 0.12]
    rows = []
    t = datetime(2026, 11, 2, tzinfo=timezone.utc)
    n = 0
    for day in range(days):
        for hour in range(24):
            # diurnal pattern: busy 09:00-19:00 UTC on weekdays
            base = 2.4 if (9 <= hour < 19 and day % 7 < 5) else 0.5
            for _ in range(rng.poisson(base) if hasattr(rng, "poisson")
                           else _poisson(rng, base)):
                n += 1
                team = rng.choices(teams, weights)[0]
                gpus = rng.choices([1, 2, 4, 8], [0.45, 0.25, 0.2, 0.1])[0]
                est = round(rng.lognormvariate(3.1, 1.0), 1)
                err = rng.lognormvariate(0.0, 0.55)
                actual = round(max(1.0, est * err), 1)
                prio = rng.choices(["low", "normal", "high"], [0.2, 0.65, 0.15])[0]
                out = rng.choices(["succeeded", "failed", "cancelled"],
                                  [0.86, 0.09, 0.05])[0]
                ts = t.replace(hour=hour) + __import__("datetime").timedelta(
                    days=day, minutes=rng.uniform(0, 59))
                rows.append({
                    "job_id": f"job-{n:05d}", "team": team, "gpus": gpus,
                    "est_minutes": est, "actual_minutes": actual,
                    "priority": prio, "submitted_at": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "status": out,
                })
    # sprinkle the defects the brief warns about
    for r in rng.sample(rows, k=max(1, len(rows) // 40)):
        r["team"] = ""
    for r in rng.sample(rows, k=max(1, len(rows) // 50)):
        r["gpus"] = rng.choice([3, 5, 6, 0])
    for r in rng.sample(rows, k=max(1, len(rows) // 60)):
        r["est_minutes"] = ""
    for r in rng.sample(rows, k=max(1, len(rows) // 80)):
        r["actual_minutes"] = -abs(float(r["actual_minutes"] or 10))
    for r in rng.sample(rows, k=max(1, len(rows) // 100)):
        r["priority"] = "urgent"
    rows.extend(rng.sample(rows, k=max(1, len(rows) // 120)))   # duplicate rows
    rng.shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _poisson(rng, lam: float) -> int:
    l, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= l:
            return k
        k += 1
