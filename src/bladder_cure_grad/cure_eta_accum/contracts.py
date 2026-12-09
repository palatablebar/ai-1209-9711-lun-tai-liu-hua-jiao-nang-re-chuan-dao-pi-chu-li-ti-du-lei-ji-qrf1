"""Data contracts for piecewise Arrhenius heat-equivalent gradient accumulation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ArrheniusConfig:
    """Thermodynamic reaction parameters and L2 regularization bounds."""

    activation_energy_j: float = 84500.0
    gas_constant: float = 8.314462618
    ref_temp_c: float = 165.0
    ridge_l2: float = 0.005
    max_exp_arg: float = 12.0
    min_exp_arg: float = -24.0


@dataclass(frozen=True, slots=True)
class CavityCureContribution:
    """Per-cavity accumulated equivalent cure and unnormalized gradient summary."""

    cavity_id: str
    equivalent_cure: float
    grad_w: tuple[float, float, float]
    grad_b: float
    valid_count: int
    regime: str


@dataclass(frozen=True, slots=True)
class GradAccumResult:
    """Deterministic batch gradient update and step-decayed model state."""

    batch_id: str
    policy_version: str
    revision: int
    next_step_index: int
    effective_eta: float
    batch_cure_eq: float
    grad_norm: float
    clipped: bool
    updated_weights: tuple[float, float, float]
    updated_bias: float
    next_cumulative_eta: float
    cavity_contributions: tuple[CavityCureContribution, ...]
    valid_count: int
