"""Data contracts and exceptions for the SQLite WAL curing ledger."""

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a commit or rollback presents a stale revision or digest mismatch."""


class FrozenPolicyError(RuntimeError):
    """Raised when a batch attempts to commit against a frozen or superseded policy."""


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    """Versioned curing curve, scaling, and threshold parameters."""

    policy_version: str
    revision: int
    temp_scale: float = 1.0
    pressure_scale: float = 1.0
    flux_scale: float = 1.0
    activation_temp_c: float = 135.0
    overcure_temp_c: float = 195.0
    base_eta: float = 0.045
    step_decay: float = 0.08
    max_grad_norm: float = 4.0
    undercure_min_eq: float = 0.82
    frozen: bool = False


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """Persisted model weights and cumulative equivalent cure state."""

    checkpoint_id: str
    policy_version: str
    revision: int
    step_index: int
    weights: tuple[float, float, float]
    bias: float
    cumulative_eta: float
    frozen: bool = False


@dataclass(frozen=True, slots=True)
class BatchCommitRecord:
    """Persisted curing batch commit row."""

    batch_id: str
    press_id: str
    policy_version: str
    revision: int
    checkpoint_id: str
    payload_digest: str
    status: str
    verdict: str
    cure_eq: float
    created_seq: int


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    """Outcome receipt returned after idempotent batch commit or deduplication."""

    batch_id: str
    status: str
    policy_version: str
    revision: int
    step_index: int
    checkpoint_id: str
    payload_digest: str
    verdict: str
    frozen_batches: tuple[str, ...] = ()
