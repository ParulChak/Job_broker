from __future__ import annotations

from dataclasses import dataclass, asdict

from .clock import MINUTE


@dataclass
class BrokerConfig:
    policy: str = "fair_share"
    # Requirement 3: idle reaper threshold, configurable.
    idle_minutes: float = 8.0
    # Security's rule: one team's data must never sit on a machine at the
    # same time as another team's job. Default ON; the replay can turn it
    # off to price what the rule costs.
    single_tenant: bool = True
    # Optional 35%-price interruptible nodes. Default OFF (see ANALYSIS.md).
    use_interruptible: bool = False
    # Only jobs this short and this un-urgent are allowed on interruptible
    # nodes, when they are enabled at all.
    interruptible_max_minutes: float = 60.0
    max_nodes: int = 10
    # How often the housekeeping tick runs (reaper + re-evaluate queue).
    tick_seconds: float = 30.0
    # Backoff after CapacityUnavailable, in seconds. Bursty failures mean an
    # immediate retry is almost certainly wasted, so we back off hard.
    backoff_start: float = 30.0
    backoff_max: float = 300.0
    seed: int = 7

    def to_dict(self) -> dict:
        return asdict(self)
