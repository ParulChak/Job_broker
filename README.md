# Northwind Job Broker

A shared service that accepts GPU jobs from teams, places them on rented
nodes, starts and stops those nodes to control cost, and reports what each
team spent.

Everything is simulated: a fake cloud provider, a simulated clock, no real
sleeps anywhere. A week-long trace replays in about a second.

## Run it

```bash
./run.sh
```

Then open <http://localhost:8077> for the page, or
<http://localhost:8077/docs> for the generated API reference.

```bash
# tests (45 of them, well under a second)
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest -q

# replay a trace, with one alternative policy for comparison
./.venv/bin/python -m broker.replay data/01a_trace.csv

# the full matrix behind ANALYSIS.md
./.venv/bin/python -m broker.replay data/01a_trace.csv --sweep
```

Python 3.10+. FastAPI, uvicorn, pytest — nothing else.

## What is where

| file | what it holds |
|---|---|
| `broker/clock.py` | simulated clock and event heap |
| `broker/provider.py` | the fake cloud: boots, bursty capacity failures, spot interruptions, billing |
| `broker/models.py` | `Job`, `Node`, node catalogue |
| `broker/store.py` | SQLite persistence (requirement 7) |
| `broker/scheduler.py` | the two queue-ordering policies, and why |
| `broker/broker.py` | placement, launching, the idle reaper — the core |
| `broker/cost.py` | cost attribution (requirement 6) |
| `broker/trace.py` | the defensive CSV loader |
| `broker/replay.py` | the replay harness and comparison table |
| `broker/api.py` | HTTP API (requirement 9) |
| `web/index.html` | the front end |
| `ANALYSIS.md` | replay results and what they say |

The reasoning for each significant decision is in a docstring at the top of
the file that implements it, not only here.

## The shape of it

One discrete-event engine, two drivers.

The broker owns a min-heap of events on a simulated clock — a node finishes
booting, a job ends, an interruption notice arrives, a housekeeping tick
fires. Both the HTTP service and the trace replay are thin drivers that push
events into that same engine. The replay drains the heap as fast as the CPU
allows; the API advances simulated time in step with real time at a
configurable multiplier (default 60x, so you watch a minute of cluster time
per second).

That is the decision the rest of the design hangs off. It is why the whole
test suite runs in half a second, why the replay is reproducible from a
seed, and why there is exactly one scheduler implementation rather than one
for the simulation and one for the service.

The broker is single-threaded. The API takes one lock per request and the
background ticker takes the same one. A scheduler whose ordering depends on
thread interleaving is not one you can test or explain.

## The API

| method | path | does |
|---|---|---|
| `POST` | `/jobs` | submit; `idempotency_key` honoured. Returns `{created, job}` |
| `GET` | `/jobs` | list, filter by `?state=` `?team=` |
| `GET` | `/jobs/{id}` | one job |
| `POST` | `/jobs/{id}/cancel` | cancel, queued or running |
| `POST` | `/jobs/{id}/complete` | report completion from outside |
| `GET` | `/queue` | the queue **in scheduling order** under the live policy |
| `GET` | `/nodes` | live nodes; `?all=true` includes terminated ones |
| `GET` | `/cost` | GPU-hours and cost per team; `?start=` `?end=` window |
| `GET` | `/state` | everything the page needs, one call |
| `GET`/`POST` | `/config` | read or change policy, idle threshold, tenancy, spot |
| `POST` | `/admin/advance` | jump simulated time forward N minutes |
| `POST` | `/admin/speed` | simulated seconds per real second (0 pauses) |

```bash
curl -X POST localhost:8077/jobs -H 'content-type: application/json' \
  -d '{"team":"vision","gpus":4,"est_minutes":45,"priority":"high","idempotency_key":"ci-7781"}'
```

Submitting the same `idempotency_key` twice returns the original job with
`"created": false`. It never creates a second job, and never mutates the
first — a client retrying after a timeout gets its job back, not a duplicate
bill.

## The decisions, in one place

**Fairness** — priority first, then the team that has used least recently
(6-hour half-life on GPU-seconds, in-flight work counted immediately), then
submission order. Jobs age up one priority rank per 30 minutes of waiting,
capped at +2. While other teams are waiting, no team may hold more than an
equal share of cluster GPUs; when nobody else is waiting the cap lifts, so
GPUs are never held back from a team that is alone in asking.

Strict priority-then-FIFO — the obvious answer, and the baseline this is
measured against — lets one team starve the rest indefinitely by submitting
`high` forever. The aging rule, not the fairness term, is what actually
guarantees a `low` job runs: a single team can submit everything, and then
the fairness term has nobody to compare it against.

The cap gates **launching a new node**, never placing a job on a GPU that is
already running and already paid for. An earlier version checked it on
placement too, and the trace showed why that is wrong: during one team's
burst, paid-for GPUs sat idle to protect teams that had nothing to run. That
cost 58 minutes of p90 and is now pinned by a test.

**High priority** means it goes first in the queue. It does not preempt.
Killing a running job to satisfy a label throws away GPU-hours already paid
for, and under this brief's cost pressure that is the wrong trade. One line
in `_schedule` to change it.

**Security's rule is on by default.** No two teams share a node. This is not
free — see ANALYSIS.md for what it costs — but Security stated a constraint,
not a preference, and the others stated preferences. It is a config flag so
the price is visible rather than argued about.

**The idle reaper runs at 2 minutes**, not the 8 I first chose. Measured
across five seeds on the real trace, 2 minutes is both cheaper and faster.
The mechanism I had missed is that an idle node occupies one of the ten node
slots, so keeping it warm can block the launch of a node that actually fits
the queue. The 10-minute billing minimum is enforced separately, so a short
threshold cannot thrash — we never hand back a node we have not finished
paying for.

**Idle attribution.** A node's bill is split across the teams that used that
node, in proportion to GPU-seconds. A team that put one 1-GPU job on an
8-GPU node pays for all eight. That is deliberate: it is the only
attribution that makes the bill push back on asking for the wrong shape.
Nodes that ran nothing at all — the 3% that never boot, and nodes reaped
before anything landed — are reported as a separate `overhead` line and then
spread across teams by usage, so Finance gets an answer to "who is
accountable" and the platform team can still see the number separately.

**Launch one node per scheduling pass.** Capacity failures come in bursts
and boots take 4–8 minutes. Firing five launches the instant a queue appears
is how you pay for five nodes to absorb one spike. The 30-second tick
launches another if the queue is still there.

**Capacity failures back off exponentially** (30s → 5 min). An immediate
retry during a burst is almost certainly wasted, and the brief says the
platform team cannot be paged weekly — so the service absorbs the outage
rather than escalating.

**Interruptible nodes are off by default.** They are 35% of the price and
they are a real saving (ANALYSIS.md), but they lengthen the tail, and the ML
engineers' stated bar is a 10-minute start. Turning them on is a one-line
config change, and when on they only take `low`/`normal` jobs under an hour.
A reclaimed node's jobs are requeued from the start — we assume no
checkpointing — keeping their original submission time so the wait statistics
tell the truth about what the user experienced.

**Restart safety** persists facts, not timers. Rows record what is true; the
event heap is thrown away and rebuilt from those rows on startup. One source
of truth, no risk of the queue and the state disagreeing after a crash.
Simulated time resumes where it stopped and nodes keep billing from their
original launch time.

## What the data forced


`01a_trace.csv` is deliberately imperfect. `broker/trace.py` repairs what it
can and **prints every repair it made before any results**, because a number
computed over quietly-dropped rows is not a number. GPU counts outside
{1,2,4,8} are rounded up (that is what a scheduler would actually have to
place), missing estimates take the median, missing teams become `unknown`
and stay in the bill rather than disappearing from it. The one unrecoverable
defect is a missing submission time: without it there is no wait time and no
position in the queue, so those rows are dropped and counted.

## Honest notes

**Time spent:** _[fill in: started …, finished …, roughly N hours including
AI time]_.

**AI tools:** Claude (Claude Code) was used throughout — for the initial
design discussion, for writing most of the implementation and tests, and for
drafting this README and ANALYSIS.md. The architecture decisions, the
fairness policy and the cost-attribution choice were mine; Claude wrote them
down and implemented them. Every file has been read and understood.

**`data/synthetic_trace.csv`** is a stand-in generated by
`broker.trace.synthesise()`, used to build the pipeline before the real file
was in hand. Every number in ANALYSIS.md comes from the real
`data/01a_trace.csv`. The stand-in is kept because the tests use it, and
because it is a fair record of how far a self-made fixture got me: it was
too thin to contend at all, reported the two policies as a dead tie, and hid
a real bug that the real trace found in minutes.

## What I cut, and what I would do next

Cut, deliberately:

- **Angular.** The role track prefers it. I shipped one self-contained HTML
  page with no build step and no CDN, because "we must be able to run it in
  under 10 minutes" is a harder constraint than a framework preference, and
  the 45 minutes the brief budgets for the front end goes further into a
  working page than into `ng new`. The page does the job: queue in real
  scheduling order, node GPU occupancy, cost split three ways, live policy
  switching.
- **Authentication.** There is no auth on the API. A real broker needs a
  team identity it can trust — right now `team` is whatever the client
  claims, which also means Security's tenancy rule is only as good as the
  caller's honesty.
- **Backfill.** The scheduler will leave a node half-empty rather than run a
  small job ahead of a large one that cannot fit. A backfill pass that runs
  short jobs into holes they can vacate before the big job's node is ready
  would reclaim a visible slice of the idle time.
- **Estimate correction.** The scheduler trusts `est_minutes`, and the trace
  shows estimates are wrong by a wide margin — a 60-minute estimate that ran
  2,880 minutes, a 240-minute estimate that ran 2,783. Scaling by each team's
  historical error would improve both packing and spot eligibility.

Next, in order (reasoning and numbers in ANALYSIS.md):

1. **Launch proportionally to queued demand**, capped. One node per pass is
   right for a trickle and far too slow for the 200-job burst in this trace,
   which is where almost all of the p90 lives.
2. **Right-size for singleton jobs.** `platform` pays 28% more than
   `forecast` for comparable work because small jobs land alone on large
   nodes.
3. **Predictive pre-warming.** The p50 of 6 minutes is almost exactly a cold
   boot; no queue policy can beat that, only having a node up already.
4. A per-team budget with a soft cap, now that the cost report makes one
   enforceable.
5. Replace the in-process event loop with a durable queue if this ever needs
   more than one process.
