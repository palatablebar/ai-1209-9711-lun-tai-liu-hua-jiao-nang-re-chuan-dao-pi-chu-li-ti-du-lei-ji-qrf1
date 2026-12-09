"""Data contracts for 5-way parity verification, fault replay, and linear benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParityModeResult:
    """Summary outputs produced by one execution topology."""

    mode_name: str
    valid_count: int
    total_temp_c: float
    batch_cure_eq: float
    updated_weights: tuple[float, float, float]
    reduction_digest: str


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and sharded runs."""

    batch_id: str
    passed: bool
    max_weight_diff: float
    max_cure_diff: float
    modes: tuple[ParityModeResult, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Linear O(N) runtime, P95 latency, and tracemalloc peak memory report."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_s: float
    p95_chunk_ms: float
    peak_memory_kib: float
    linear_ratio: float
    parity_ok: bool


@dataclass(frozen=True, slots=True)
class FaultReplayCase:
    """Outcome of a single deterministic fault-replay scenario."""

    case_name: str
    passed: bool
    detail: str
