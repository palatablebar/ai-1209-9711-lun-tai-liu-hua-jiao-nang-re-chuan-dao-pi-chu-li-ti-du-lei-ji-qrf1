"""Data contracts for 1e-8 fixed-scale exact thermal reduction."""

from dataclasses import dataclass

from bladder_cure_grad.cavity_zero_mask.contracts import NormalizedProbe

FIXED_SCALE: int = 100_000_000


@dataclass(slots=True)
class ExactAccumulatorState:
    """Mutable fixed-scale integer accumulator with residual carry."""

    int_scaled_sum: int = 0
    residual_carry: float = 0.0
    count: int = 0

    def add(self, value: float, scale: int = FIXED_SCALE) -> None:
        whole = int(value)
        frac = value - whole
        frac_scaled = round(frac * scale)
        self.int_scaled_sum += whole * scale + frac_scaled
        rem = frac - (frac_scaled / scale)
        self.residual_carry += rem
        self.count += 1

    def merge(self, other: "ExactAccumulatorState") -> None:
        self.int_scaled_sum += other.int_scaled_sum
        self.residual_carry += other.residual_carry
        self.count += other.count

    def value(self, scale: int = FIXED_SCALE) -> float:
        return (self.int_scaled_sum / scale) + self.residual_carry


@dataclass(frozen=True, slots=True)
class ReducedCavityBucket:
    """Deterministic thermal summary for a single press cavity."""

    cavity_id: str
    policy_version: str
    revision: int
    valid_count: int
    sum_temp_c: float
    sum_pressure_mpa: float
    sum_flux: float
    sum_target: float
    sum_duration_s: float
    mean_temp_c: float
    mean_pressure_mpa: float
    mean_flux: float


@dataclass(frozen=True, slots=True)
class ExactReductionOutput:
    """Canonical order-invariant reduction output across all curing cavities."""

    batch_id: str
    press_id: str
    policy_version: str
    revision: int
    valid_count: int
    total_temp_c: float
    total_pressure_mpa: float
    total_flux: float
    total_target: float
    total_duration_s: float
    cavity_buckets: tuple[ReducedCavityBucket, ...]
    ordered_probes: tuple[NormalizedProbe, ...]
    reduction_digest: str
