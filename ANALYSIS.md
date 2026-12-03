# Replay analysis — `01a_trace.csv`

493 usable rows over 158.6 hours (2025-03-03 → 2025-03-09), five teams,
replayed through the simulator in about a second.

Reproduce:

```bash
./.venv/bin/python -m broker.replay data/01a_trace.csv --sweep
```

Raw output: [`results/sweep_real.json`](results/sweep_real.json). Single-run
tables below use `seed=7`; every **comparison** is the mean of five seeds
(1, 3, 7, 11, 23), because a single seed turned out to be badly misleading
here — see "What the seeds taught me".

## Data quality

| count | what the loader did |
|---|---|
| 14 | identical rows → collapsed through one idempotency key |
| 1 | `gpus=3` → rounded up to 4 |
| 1 | `gpus=16` → **rejected**, no node is that big |

**493 rows became 479 jobs.** The duplicates are the interesting part. This
trace has no `job_id` column, so the key is derived from the row's content —
UTC timestamp, team, GPUs, estimate, actual, priority, outcome. Two rows
identical in all of those are one submission recorded twice, which is
precisely what requirement 1 asks the broker to collapse, and what a client
retrying after a timeout produces.

Normalising to UTC *before* fingerprinting matters. One pair is the same
submission written once as `2025-03-05T18:01:00Z` and once as
`2025-03-05T19:01:00+01:00`. On the raw strings those are two jobs; in UTC
they are one. Fifteen rows in this trace carry non-UTC offsets.

The judgement call is the 06:10–06:15 burst on 2025-03-05, where ~200
near-identical 1-GPU `vision` jobs arrive in five minutes. A handful share
both a timestamp and a duration, and collapsing them may merge two genuinely
distinct jobs. I collapse them anyway, because the broker cannot tell the
difference either — that is the whole reason a client supplies the key.
`--keep-duplicates` treats every row separately if you want to see the
difference.

`gpus=16` is the one row I refuse. A job runs on one node and the largest
node has 8 GPUs, so it can never be placed. The API answers 400. Silently
shrinking it to 8 would have produced a wait time and a bill for work that
could not have run.

## Headline: the shipped policy

`fair_share`, single-tenant, 2-minute idle reaper, `seed=7`.

| team | jobs | p50 | p90 | p95 | p99 | >10 min | GPU-h | $ |
|---|---|---|---|---|---|---|---|---|
| vision | 255 | 30.3 | 88.7 | 96.2 | 102.1 | 58% | 381.4 | 1669.29 |
| nlp | 81 | 4.5 | 9.8 | 16.5 | 31.7 | 10% | 369.3 | 1560.76 |
| forecast | 63 | 1.0 | 6.4 | 10.1 | 12.0 | 6% | 166.8 | 747.53 |
| speech | 56 | 6.1 | 26.5 | 36.6 | 51.3 | 20% | 985.6 | 2958.40 |
| platform | 24 | 2.9 | 47.6 | 83.2 | 87.9 | 17% | 192.8 | 954.19 |
| **all** | **479** | **6.0** | **75.8** | **90.3** | **101.8** | **36%** | **2096** | **7890** |

Wait times are minutes from submission to start. 199 nodes launched, 13
launches refused for capacity, 10 never came up. Idle and waste are **27%**
of the $7,890 provider bill — close to Finance's "about a third".

**The median job starts in 6 minutes. The p90 is 76.** That gap is the
whole story of this trace, and it is one team's doing: `vision` submits 255
of the 479 jobs, 200 of them inside a five-minute burst, and its p90 is 88.7
minutes against `forecast`'s 6.4. The burst is 200 one-GPU jobs against a
ceiling of 10 nodes — at most 80 GPUs if every node were a g8, and single
tenancy means `vision` cannot borrow anyone else's. The queue is a physical
consequence of the cap, not a scheduling mistake. **No queue policy fixes
this**; only more nodes, or smaller ones packed better, would.

`speech` is the opposite shape: 56 jobs, 985.6 GPU-hours — more than half
the cluster's total work — because it runs 8-GPU jobs for hours. It pays
$2,958, the largest bill, and that is correct.

The cost attribution does its job on `platform`: 192.8 GPU-hours for $954,
against `forecast`'s 166.8 GPU-hours for $747. Similar work, 28% more money,
because `platform`'s jobs are 1- and 2-GPU requests that sat alone on nodes.
That is the number that makes "ask for the right size" an argument someone
can have.

## The comparison (mean of 5 seeds)

| run | p90 (min) | total $ | idle+waste |
|---|---|---|---|
| **fair_share, single-tenant** (shipped) | **66.7** | **8,129** | 29% |
| fifo_priority, single-tenant | 73.2 | 8,300 | 31% |
| fair_share, multi-tenant | 60.4 | 7,677 | 26% |
| fair_share, interruptible on | 72.8 | 6,226 | 35% |

### fair_share vs. fifo_priority

**6.5 minutes better at p90 and 2% cheaper.** Not a large win, but a
consistent one, and in the direction fairness is supposed to push: the
policy stops `vision`'s burst from monopolising the next node while four
other teams wait behind it, and the smaller teams' p90s are what improve.

I would not have written that sentence from the first run I did. See below.

### Security's rule costs about 6% and 6 minutes

Letting two teams share a node saves $452/week (5.6%) and cuts p90 from 66.7
to 60.4 minutes, with much lower variance across seeds. That is the price of
"one team's data must never sit on a machine at the same time as another
team's job", measured. It is affordable, and I would not argue with Security
over it — but Northwind now knows the figure rather than guessing it.

### Interruptible nodes: 23% cheaper, and still off by default

$6,226 against $8,129 — the largest single saving available — for p90 rising
66.7 → 72.8 minutes. It stays off for the same two reasons as before: it
trades the ML engineers' stated requirement against Finance's, which is
Northwind's call and not a default; and the interruption model is an
exponential hazard chosen to land near "about 5% of node-hours", documented
as an approximation in `provider.py`. Real spot markets correlate
interruptions across nodes. A 23% saving on a model I do not fully trust is
a reason to run an experiment, not to flip a switch.

## What the seeds taught me

My first run of this trace said `fair_share` had a p90 of **96.5 minutes**
against `fifo_priority`'s 57.9 — the fairness policy looking far worse than
the baseline it was meant to beat. Two separate things were wrong, and both
are worth more than the numbers they produced.

**1. A real bug in the fairness cap.** The per-team GPU cap was being applied
when *placing* jobs, not only when *launching* nodes. During `vision`'s
burst, `vision` was held to its equal share while the teams it was being
fair to had nothing to run — so paid-for GPUs sat idle to protect teams that
could not use them. That is not fairness, it is waste. The cap now gates
only the decision to buy a new node; a job may always land on a GPU that is
already running and already paid for. That single change took `vision`'s p90
from 124 to 66 minutes.
[`test_fairness_cap_never_leaves_a_paid_for_gpu_idle`](tests/test_scheduling.py)
pins it so it cannot come back.

**2. A bad default, hidden by a lucky seed.** The idle reaper was set to 8
minutes on the reasoning that a node kept 8 idle minutes costs less than
paying for a boot twice. On one seed, 8 minutes gave a p90 of 58.7 while
both 2 and 20 minutes gave 75+. Across five seeds the picture inverted: 2
minutes averages 66.7, 8 minutes averages 79.6, and 2 minutes is also
cheaper. The 58.7 was noise.

The mechanism I had missed: **an idle node occupies one of the ten node
slots.** Keeping it warm does not just cost money, it can block the launch
of a node that actually fits the queue. The 10-minute billing minimum is
enforced separately, so a short threshold cannot cause thrash — we never
hand back a node we have not finished paying for. The default is now 2
minutes.

Both corrections came from the real trace. The stand-in I built first was
too thin to contend at all, and reported `fair_share` and `fifo_priority` as
a dead tie — which told me nothing, and hid a bug.

## What I would change first

1. **Backfill the burst.** 200 one-GPU jobs against nodes with 4 and 8 GPUs
   is the single biggest recoverable loss here. The scheduler already packs
   same-team jobs onto one node, but it launches at most one node per pass,
   so the burst drains slowly. Launching proportionally to queued demand,
   capped, would cut `vision`'s p90 sharply.
2. **Right-size for small jobs.** `platform` pays 28% more than `forecast`
   for comparable work because 1- and 2-GPU jobs land alone on larger nodes.
   Preferring `g1` for singleton jobs with no queue behind them is a small
   change with a visible billing effect.
3. **Treat estimates as unreliable.** They are wrong by a lot here: a 60-
   minute estimate that ran 2,880 minutes, a 240-minute estimate that ran
   2,783. The scheduler trusts `est_minutes` for spot eligibility and node
   sizing. Scaling by each team's historical estimate error would be cheap
   and would stop long jobs being placed as if they were short.
4. **Pre-warm into the ramp.** The p50 of 6 minutes is almost exactly a cold
   boot. Nothing in the queue policy can beat that; only having a node up
   before the work arrives can.
