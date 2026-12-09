"""Data contracts for under-cure risk arbitration and cavity outlier gating."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ArbiterConfig:
    """Outlier quarantine, long-tail down-weighting, and parity tolerances."""

    outlier_z_threshold: float = 4.5
    long_tail_z_threshold: float = 2.0
    long_tail_weight: float = 0.35
    parity_tolerance: float = 1e-7
    min_scale_floor: float = 1e-4


@dataclass(frozen=True, slots=True)
class CavityVerdict:
    """Per-cavity disposition from the under-cure and outlier arbiter."""

    cavity_id: str
    cure_eq: float
    z_score: float
    status: str
    applied_weight: float
    reason: str


@dataclass(frozen=True, slots=True)
class ArbiterDecision:
    """Batch-level gate outcome controlling ledger commit or under-cure interception."""

    batch_id: str
    policy_version: str
    revision: int
    verdict: str
    accepted: bool
    effective_cure_eq: float
    parity_delta: float
    quarantined_cavities: tuple[str, ...]
    downweighted_cavities: tuple[str, ...]
    cavity_verdicts: tuple[CavityVerdict, ...]
    reason: str
