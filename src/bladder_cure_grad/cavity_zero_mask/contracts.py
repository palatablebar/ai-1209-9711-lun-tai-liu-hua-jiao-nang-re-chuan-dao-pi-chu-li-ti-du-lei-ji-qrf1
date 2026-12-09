"""Data contracts for thermal probe scaling and padding/sentinel isolation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MaskConfig:
    """Sensor isolation thresholds and numerical denominator floor."""

    sentinel_value: float = -9999.0
    min_scale_floor: float = 1e-6
    temp_min_c: float = -50.0
    temp_max_c: float = 350.0
    pressure_min_mpa: float = 0.0
    pressure_max_mpa: float = 25.0


@dataclass(frozen=True, slots=True)
class NormalizedProbe:
    """Probe reading after versioned scaling, sentinel isolation, and padding mask."""

    sample_id: str
    cavity_id: str
    channel: str
    cycle_ts_ms: int
    scaled_temp_c: float
    scaled_pressure_mpa: float
    scaled_flux: float
    cure_target: float
    duration_s: float
    weight: float
    is_valid: bool
    is_padding: bool
    isolation_reason: str | None = None

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.cavity_id, self.channel, self.cycle_ts_ms, self.sample_id)


@dataclass(frozen=True, slots=True)
class ProbeMoments:
    """Anchor-shifted mean and floored standard deviation across valid probes."""

    count: int
    mean_temp_c: float
    std_temp_c: float
    mean_pressure_mpa: float
    std_pressure_mpa: float
    mean_flux: float
    std_flux: float


@dataclass(frozen=True, slots=True)
class MaskedBatchResult:
    """Version-bound normalized probes and isolation telemetry for a curing batch."""

    batch_id: str
    press_id: str
    policy_version: str
    revision: int
    probes: tuple[NormalizedProbe, ...]
    moments: ProbeMoments
    valid_count: int
    padding_count: int
    sentinel_count: int
    non_finite_count: int
