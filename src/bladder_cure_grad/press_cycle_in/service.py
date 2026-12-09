"""Press cycle batch ingestion, window gating, and micro-batch chunking."""

from typing import Iterable

from .contracts import (
    CuringProbeSample,
    CycleWindowConfig,
    IngestBatchPlan,
    MicroBatchChunk,
    WindowRejectRecord,
)


def make_padding_slot(chunk_idx: int, slot_idx: int, cycle_ts_ms: int) -> CuringProbeSample:
    """Create an inert zero-contribution padding slot for fixed-width chunking."""
    return CuringProbeSample(
        sample_id=f"__pad_{chunk_idx}_{slot_idx}",
        cavity_id="__pad__",
        channel="pad",
        cycle_ts_ms=cycle_ts_ms,
        steam_temp_c=0.0,
        nitrogen_mpa=0.0,
        bladder_flux=0.0,
        cure_target=0.0,
        duration_s=0.0,
        is_padding=True,
    )


class PressCycleIngestor:
    """Gates curing telemetry by time window, isolates padding, and chunks batches."""

    def __init__(self, config: CycleWindowConfig) -> None:
        self._config = config

    @property
    def config(self) -> CycleWindowConfig:
        return self._config

    def _classify_timestamp(self, cycle_ts_ms: int) -> str | None:
        earliest_ms = self._config.window_start_ms - self._config.allow_late_ms
        if cycle_ts_ms > self._config.window_end_ms:
            return "future_window_leak"
        if cycle_ts_ms < earliest_ms:
            return "expired_late_sample"
        return None

    def ingest_batch(
        self,
        batch_id: str,
        press_id: str,
        policy_version: str,
        raw_samples: Iterable[CuringProbeSample],
        *,
        micro_batch_size: int | None = None,
        pad_to_multiple: bool | None = None,
    ) -> IngestBatchPlan:
        """Filter raw samples through window gates and produce deterministic chunks."""
        chunk_size = micro_batch_size if micro_batch_size is not None else self._config.micro_batch_size
        if chunk_size <= 0:
            raise ValueError("micro_batch_size must be > 0")
        do_pad = pad_to_multiple if pad_to_multiple is not None else self._config.pad_to_multiple

        raw_list = list(raw_samples)
        accepted: list[CuringProbeSample] = []
        rejected: list[WindowRejectRecord] = []
        explicit_padding = 0

        for item in raw_list:
            if item.is_padding:
                explicit_padding += 1
                continue
            reason = self._classify_timestamp(item.cycle_ts_ms)
            if reason is not None:
                rejected.append(
                    WindowRejectRecord(
                        sample_id=item.sample_id,
                        cavity_id=item.cavity_id,
                        reason=reason,
                        cycle_ts_ms=item.cycle_ts_ms,
                    )
                )
                continue
            accepted.append(item)

        accepted.sort(key=lambda s: s.canonical_key())
        chunks: list[MicroBatchChunk] = []
        generated_padding = 0

        if accepted:
            for idx in range(0, len(accepted), chunk_size):
                slice_items = list(accepted[idx : idx + chunk_size])
                valid_cnt = len(slice_items)
                pad_cnt = 0
                if do_pad and valid_cnt < chunk_size:
                    pad_cnt = chunk_size - valid_cnt
                    generated_padding += pad_cnt
                    for slot_i in range(pad_cnt):
                        slice_items.append(
                            make_padding_slot(len(chunks), slot_i, self._config.window_end_ms)
                        )
                chunks.append(
                    MicroBatchChunk(
                        chunk_index=len(chunks),
                        samples=tuple(slice_items),
                        valid_count=valid_cnt,
                        padding_count=pad_cnt,
                    )
                )
        elif explicit_padding > 0 or do_pad:
            pad_cnt = max(explicit_padding, chunk_size if do_pad else 0)
            if pad_cnt > 0:
                generated_padding += pad_cnt
                pad_items = tuple(
                    make_padding_slot(0, slot_i, self._config.window_end_ms)
                    for slot_i in range(pad_cnt)
                )
                chunks.append(
                    MicroBatchChunk(
                        chunk_index=0,
                        samples=pad_items,
                        valid_count=0,
                        padding_count=pad_cnt,
                    )
                )

        return IngestBatchPlan(
            batch_id=batch_id,
            press_id=press_id,
            policy_version=policy_version,
            chunks=tuple(chunks),
            valid_samples=tuple(accepted),
            rejected=tuple(rejected),
            total_raw=len(raw_list),
            total_padding=explicit_padding + generated_padding,
        )

    def split_by_cavity_shards(
        self,
        plan: IngestBatchPlan,
        shard_count: int = 2,
    ) -> list[IngestBatchPlan]:
        """Partition an ingested plan into cavity shards while preserving canonical keys."""
        if shard_count <= 0:
            raise ValueError("shard_count must be > 0")
        buckets: list[list[CuringProbeSample]] = [[] for _ in range(shard_count)]
        cavities = sorted({s.cavity_id for s in plan.valid_samples})
        cavity_to_shard = {cav: idx % shard_count for idx, cav in enumerate(cavities)}
        for sample in plan.valid_samples:
            buckets[cavity_to_shard[sample.cavity_id]].append(sample)

        shard_plans: list[IngestBatchPlan] = []
        for s_idx, bucket in enumerate(buckets):
            bucket.sort(key=lambda s: s.canonical_key())
            chunk_size = self._config.micro_batch_size
            chunks: list[MicroBatchChunk] = []
            for offset in range(0, len(bucket), chunk_size):
                sub = tuple(bucket[offset : offset + chunk_size])
                chunks.append(
                    MicroBatchChunk(
                        chunk_index=len(chunks),
                        samples=sub,
                        valid_count=len(sub),
                        padding_count=0,
                    )
                )
            shard_plans.append(
                IngestBatchPlan(
                    batch_id=f"{plan.batch_id}::shard-{s_idx}",
                    press_id=plan.press_id,
                    policy_version=plan.policy_version,
                    chunks=tuple(chunks),
                    valid_samples=tuple(bucket),
                    rejected=(),
                    total_raw=len(bucket),
                    total_padding=0,
                )
            )
        return shard_plans

    @staticmethod
    def build_sample_dicts(records: Iterable[dict]) -> list[CuringProbeSample]:
        """Parse JSON-compatible dictionaries into validated CuringProbeSample records."""
        parsed: list[CuringProbeSample] = []
        for idx, row in enumerate(records):
            parsed.append(
                CuringProbeSample(
                    sample_id=str(row.get("sample_id") or f"smp-{idx:04d}"),
                    cavity_id=str(row.get("cavity_id") or "cav-01"),
                    channel=str(row.get("channel") or "steam"),
                    cycle_ts_ms=int(row["cycle_ts_ms"]),
                    steam_temp_c=row.get("steam_temp_c"),
                    nitrogen_mpa=row.get("nitrogen_mpa"),
                    bladder_flux=row.get("bladder_flux"),
                    cure_target=row.get("cure_target"),
                    duration_s=float(row.get("duration_s", 10.0)),
                    is_padding=bool(row.get("is_padding", False)),
                )
            )
        return parsed
