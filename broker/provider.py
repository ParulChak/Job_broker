"""A fake cloud provider with the warts described in the brief.

Modelled quirks, and how:

  capacity          Failures come in bursts, not independently. The provider
                    is a 2-state Markov chain: PLENTIFUL (launches almost
                    always accepted) and SCARCE (most rejected). It flips
                    between them on a timescale of tens of minutes, so a
                    retry 30s later usually fails too -- which is exactly
                    the behaviour that punishes a naive retry loop.

  boot time         Uniform 4-8 minutes.

  dead launches     3% of launches never become ready; the provider admits
                    it only after 15 minutes. You are billed for all 15.

  billing           Per second from launch, 10-minute minimum. Enforced in
                    Node.billed_seconds, not here -- the provider just
                    records launch/terminate times.

  interruptible     35% of list price. Each interruptible node draws an
                    interruption time from Exponential(mean 10h) at launch,
                    with a 2-minute warning. A node that lives its full life
                    under that hazard loses ~5% of its node-hours, which is
                    the "about 5% of node-hours" figure in the brief. This
                    is an approximation and is documented as one.

Everything is driven by a seeded RNG, so a replay is reproducible.
"""
from __future__ import annotations

import itertools
import random

from .clock import MINUTE
from .models import NODE_TYPES

BOOT_MIN = 4 * MINUTE
BOOT_MAX = 8 * MINUTE
DEAD_LAUNCH_RATE = 0.03
DEAD_LAUNCH_TIMEOUT = 15 * MINUTE
INTERRUPT_MEAN_SECONDS = 10 * 3600.0
INTERRUPT_WARNING = 2 * MINUTE
MAX_ALIVE_NODES = 10


class CapacityUnavailable(Exception):
    """The provider has none of that node type to give right now."""


class FakeProvider:
    def __init__(self, seed: int = 7, max_alive: int = MAX_ALIVE_NODES) -> None:
        self.rng = random.Random(seed)
        self.max_alive = max_alive
        self._ids = itertools.count(1)
        self.alive_ids: set[str] = set()
        # Capacity regime
        self._scarce = False
        self._regime_until = 0.0
        self.launch_attempts = 0
        self.launch_rejections = 0

    # -- capacity regime --------------------------------------------------
    def _roll_regime(self, now: float) -> None:
        """Flip between PLENTIFUL and SCARCE on a slow timescale."""
        if now < self._regime_until:
            return
        if self._scarce:
            self._scarce = False
            self._regime_until = now + self.rng.uniform(60 * MINUTE, 240 * MINUTE)
        else:
            # ~1 in 6 regime changes drops us into a scarcity burst
            self._scarce = self.rng.random() < 0.18
            span = (10 * MINUTE, 40 * MINUTE) if self._scarce else (45 * MINUTE, 180 * MINUTE)
            self._regime_until = now + self.rng.uniform(*span)

    def capacity_regime(self, now: float) -> str:
        self._roll_regime(now)
        return "scarce" if self._scarce else "plentiful"

    # -- the two API calls the brief names --------------------------------
    def launch_node(self, node_type: str, now: float, interruptible: bool = False) -> dict:
        """Returns a launch record, or raises CapacityUnavailable.

        The record tells the broker what will happen to this node and when,
        so the broker can schedule the matching events. In a real provider
        you would discover these by polling; here we hand them over up front
        and the broker is careful never to peek at anything it couldn't know
        (it uses `ready_at` only to set a timer, never to plan ahead).
        """
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type!r}")
        if len(self.alive_ids) >= self.max_alive:
            raise CapacityUnavailable("account limit of %d live nodes reached" % self.max_alive)

        self.launch_attempts += 1
        self._roll_regime(now)
        reject_p = 0.65 if self._scarce else 0.02
        if self.rng.random() < reject_p:
            self.launch_rejections += 1
            raise CapacityUnavailable(f"no {node_type} capacity")

        node_id = f"n-{next(self._ids):04d}"
        self.alive_ids.add(node_id)

        dead = self.rng.random() < DEAD_LAUNCH_RATE
        rec = {
            "node_id": node_id,
            "type": node_type,
            "interruptible": interruptible,
            "launched_at": now,
            "ready_at": None if dead else now + self.rng.uniform(BOOT_MIN, BOOT_MAX),
            "fails_at": now + DEAD_LAUNCH_TIMEOUT if dead else None,
            "interrupt_at": None,
        }
        if interruptible and not dead:
            life = self.rng.expovariate(1.0 / INTERRUPT_MEAN_SECONDS)
            rec["interrupt_at"] = rec["ready_at"] + life
        return rec

    def terminate_node(self, node_id: str, now: float) -> None:
        self.alive_ids.discard(node_id)

    # -- restart safety ---------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "rng": self.rng.getstate(),
            "alive_ids": sorted(self.alive_ids),
            "next_id": next(self._ids),
            "scarce": self._scarce,
            "regime_until": self._regime_until,
            "launch_attempts": self.launch_attempts,
            "launch_rejections": self.launch_rejections,
        }

    def restore(self, snap: dict) -> None:
        self.rng.setstate(_as_rng_state(snap["rng"]))
        self.alive_ids = set(snap["alive_ids"])
        self._ids = itertools.count(snap["next_id"] + 1)
        self._scarce = snap["scarce"]
        self._regime_until = snap["regime_until"]
        self.launch_attempts = snap.get("launch_attempts", 0)
        self.launch_rejections = snap.get("launch_rejections", 0)


def _as_rng_state(state):
    """JSON round-trips random.getstate()'s tuple into lists; put it back."""
    version, internal, gauss = state
    return (version, tuple(internal), gauss)
