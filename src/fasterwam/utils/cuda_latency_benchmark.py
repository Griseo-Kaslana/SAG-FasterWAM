"""CUDA Event timing helpers for reproducible model-latency benchmarks."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import fmean, stdev
from typing import Callable, ContextManager, Protocol, TypeVar

import torch


T = TypeVar("T")


class CudaEvent(Protocol):
    def record(self) -> None: ...

    def synchronize(self) -> None: ...

    def elapsed_time(self, end_event: "CudaEvent") -> float: ...


@dataclass(frozen=True)
class CudaMeasurement:
    cuda_event_ms: float
    host_synchronized_ms: float


@dataclass(frozen=True)
class CudaBenchmarkResult:
    warmup_count: int
    cuda_event_samples_ms: tuple[float, ...]
    host_synchronized_samples_ms: tuple[float, ...]

    @property
    def cuda_event_mean_ms(self) -> float:
        return float(fmean(self.cuda_event_samples_ms))

    @property
    def cuda_event_std_ms(self) -> float:
        samples = self.cuda_event_samples_ms
        return float(stdev(samples)) if len(samples) > 1 else 0.0

    @property
    def host_synchronized_mean_ms(self) -> float:
        return float(fmean(self.host_synchronized_samples_ms))

    @property
    def host_synchronized_std_ms(self) -> float:
        samples = self.host_synchronized_samples_ms
        return float(stdev(samples)) if len(samples) > 1 else 0.0


@dataclass(frozen=True)
class CudaPairedBenchmarkResult:
    """Overall timings plus component timings from the same inference calls."""

    warmup_count: int
    overall: CudaBenchmarkResult
    stage_samples_ms: dict[str, tuple[float, ...]]


def measure_cuda_event(
    fn: Callable[[], T],
    *,
    synchronize: Callable[[], None] | None = None,
    event_factory: Callable[[], CudaEvent] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[CudaMeasurement, T]:
    """Run ``fn`` between CUDA Events after draining prior GPU work."""
    if synchronize is None:
        synchronize = torch.cuda.synchronize
    if event_factory is None:
        event_factory = lambda: torch.cuda.Event(enable_timing=True)

    synchronize()
    start = event_factory()
    end = event_factory()
    start.record()
    host_start = clock()
    output = fn()
    end.record()
    end.synchronize()
    return (
        CudaMeasurement(
            cuda_event_ms=float(start.elapsed_time(end)),
            host_synchronized_ms=(clock() - host_start) * 1_000.0,
        ),
        output,
    )


def run_cuda_benchmark(
    fn: Callable[[], T],
    *,
    warmup: int = 5,
    iterations: int = 10,
    synchronize: Callable[[], None] | None = None,
    event_factory: Callable[[], CudaEvent] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> CudaBenchmarkResult:
    """Run GPU-synchronized warm-up and formal CUDA Event measurements."""
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")

    for _ in range(warmup):
        measure_cuda_event(
            fn,
            synchronize=synchronize,
            event_factory=event_factory,
            clock=clock,
        )

    measurements = tuple(
        measure_cuda_event(
            fn,
            synchronize=synchronize,
            event_factory=event_factory,
            clock=clock,
        )[0]
        for _ in range(iterations)
    )
    return CudaBenchmarkResult(
        warmup_count=warmup,
        cuda_event_samples_ms=tuple(item.cuda_event_ms for item in measurements),
        host_synchronized_samples_ms=tuple(
            item.host_synchronized_ms for item in measurements
        ),
    )


def measure_cuda_paired(
    fn: Callable[[Callable[[str], ContextManager[None]]], T],
    *,
    stage_names: tuple[str, ...] = ("vae_encode", "visual", "action"),
    synchronize: Callable[[], None] | None = None,
    event_factory: Callable[[], CudaEvent] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    after_measurement: Callable[[T], None] | None = None,
) -> tuple[CudaMeasurement, T, dict[str, float]]:
    """Measure one full call and its non-synchronizing CUDA stage spans."""
    if synchronize is None:
        synchronize = torch.cuda.synchronize
    if event_factory is None:
        event_factory = lambda: torch.cuda.Event(enable_timing=True)

    synchronize()
    overall_start = event_factory()
    overall_end = event_factory()
    stage_events: dict[str, list[tuple[CudaEvent, CudaEvent]]] = {
        name: [] for name in stage_names
    }

    @contextmanager
    def stage_span(name: str):
        if name not in stage_events:
            raise ValueError(f"Unknown paired latency stage: {name}")
        start = event_factory()
        end = event_factory()
        start.record()
        try:
            yield
        finally:
            end.record()
            stage_events[name].append((start, end))

    overall_start.record()
    host_start = clock()
    output = fn(stage_span)
    overall_end.record()
    overall_end.synchronize()

    stage_samples = {
        name: sum(float(start.elapsed_time(end)) for start, end in spans)
        for name, spans in stage_events.items()
    }
    measurement = CudaMeasurement(
        cuda_event_ms=float(overall_start.elapsed_time(overall_end)),
        host_synchronized_ms=(clock() - host_start) * 1_000.0,
    )
    if after_measurement is not None:
        after_measurement(output)
    return measurement, output, stage_samples


def run_cuda_paired_benchmark(
    fn: Callable[[Callable[[str], ContextManager[None]]], T],
    *,
    warmup: int = 5,
    iterations: int = 10,
    stage_names: tuple[str, ...] = ("vae_encode", "visual", "action"),
    synchronize: Callable[[], None] | None = None,
    event_factory: Callable[[], CudaEvent] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    after_measurement: Callable[[T], None] | None = None,
) -> CudaPairedBenchmarkResult:
    """Run paired stage/overall measurements with shared warm-ups and calls."""
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")

    for _ in range(warmup):
        measure_cuda_paired(
            fn,
            stage_names=stage_names,
            synchronize=synchronize,
            event_factory=event_factory,
            clock=clock,
        )

    measurements = tuple(
        measure_cuda_paired(
            fn,
            stage_names=stage_names,
            synchronize=synchronize,
            event_factory=event_factory,
            clock=clock,
            after_measurement=after_measurement,
        )
        for _ in range(iterations)
    )
    overall_measurements = tuple(item[0] for item in measurements)
    return CudaPairedBenchmarkResult(
        warmup_count=warmup,
        overall=CudaBenchmarkResult(
            warmup_count=warmup,
            cuda_event_samples_ms=tuple(item.cuda_event_ms for item in overall_measurements),
            host_synchronized_samples_ms=tuple(
                item.host_synchronized_ms for item in overall_measurements
            ),
        ),
        stage_samples_ms={
            name: tuple(item[2][name] for item in measurements)
            for name in stage_names
        },
    )
