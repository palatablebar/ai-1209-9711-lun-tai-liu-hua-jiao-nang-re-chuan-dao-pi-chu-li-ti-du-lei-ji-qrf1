"""Data contracts for curing press cycle ingestion and micro-batch chunking."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class CycleWindowConfig:
    """Bounded curing-cycle acceptance window and chunking configuration."""

    window_start_ms: int
    window_end_ms: int
    allow_late_ms: int = 15000
    micro_batch_size: int = 8
    pad_to_multiple: bool = False

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.allow_late_ms < 0:
            raise ValueError("allow_late_ms must be >= 0")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be > 0")


@dataclass(frozen=True, slots=True)
class CuringProbeSample:
    """Single thermal/pressure reading from a tire curing press bladder cavity."""

    sample_id: str
    cavity_id: str
    channel: str
    cycle_ts_ms: int
    steam_temp_c: float | None
    nitrogen_mpa: float | None
    bladder_flux: float | None
    cure_target: float | None = None
    duration_s: float = 10.0
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, int, str]:
        """Deterministic key ensuring order-invariant downstream reduction."""
        return (self.cavity_id, self.channel, self.cycle_ts_ms, self.sample_id)


@dataclass(frozen=True, slots=True)
class WindowRejectRecord:
    """Diagnostic record for telemetry samples rejected at the time-window gate."""

    sample_id: str
    cavity_id: str
    reason: str
    cycle_ts_ms: int


@dataclass(frozen=True, slots=True)
class MicroBatchChunk:
    """Fixed-size micro-batch chunk containing valid and optional padding slots."""

    chunk_index: int
    samples: tuple[CuringProbeSample, ...]
    valid_count: int
    padding_count: int


@dataclass(frozen=True, slots=True)
class IngestBatchPlan:
    """Validated curing press batch plan passed into sensor normalization."""

    batch_id: str
    press_id: str
    policy_version: str
    chunks: tuple[MicroBatchChunk, ...]
    valid_samples: tuple[CuringProbeSample, ...]
    rejected: tuple[WindowRejectRecord, ...] = field(default_factory=tuple)
    total_raw: int = 0
    total_padding: int = 0
