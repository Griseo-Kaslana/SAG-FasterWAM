"""Optional CPU and CUDA Event spans for SAG-Coupling execution diagnostics."""

from __future__ import annotations

import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from statistics import fmean, median
from typing import Callable, Iterator, Protocol

import torch


class CudaEvent(Protocol):
    def record(self) -> None: ...

    def elapsed_time(self, end_event: "CudaEvent") -> float: ...


@dataclass(frozen=True)
class _TimingSample:
    name: str
    batch_size: int | None
    cpu_elapsed_ms: float
    start_event: CudaEvent | None
    end_event: CudaEvent | None


def _summarize_ms(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": float(fmean(values)),
        "median": float(median(values)),
        "p95": float(ordered[ceil(0.95 * len(ordered)) - 1]),
    }


class SAGCouplingExecutionTiming:
    """Collect optional SAG-Coupling spans without synchronizing the sampler.

    Call :meth:`summarize_after_synchronize` only after the caller has
    completed the enclosing CUDA request. The class intentionally does not
    synchronize events itself because that would alter SAG-Coupling's scheduling.
    """

    def __init__(
        self,
        *,
        event_factory: Callable[[], CudaEvent] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._event_factory = event_factory or (lambda: torch.cuda.Event(enable_timing=True))
        self._clock = clock
        self._samples: list[_TimingSample] = []

    @contextmanager
    def cpu_span(self, name: str) -> Iterator[None]:
        """Record CPU elapsed time only, without creating CUDA events."""
        started = self._clock()
        try:
            yield
        finally:
            self._samples.append(
                _TimingSample(
                    name=name,
                    batch_size=None,
                    cpu_elapsed_ms=(self._clock() - started) * 1_000.0,
                    start_event=None,
                    end_event=None,
                )
            )

    @contextmanager
    def cuda_span(self, name: str, *, batch_size: int | None = None) -> Iterator[None]:
        """Record CPU elapsed time and a same-stream CUDA Event interval."""
        start_event = self._event_factory()
        end_event = self._event_factory()
        start_event.record()
        started = self._clock()
        try:
            yield
        finally:
            end_event.record()
            self._samples.append(
                _TimingSample(
                    name=name,
                    batch_size=batch_size,
                    cpu_elapsed_ms=(self._clock() - started) * 1_000.0,
                    start_event=start_event,
                    end_event=end_event,
                )
            )

    def summarize_after_synchronize(self) -> dict[str, object]:
        """Serialize samples after the caller has completed the CUDA request."""
        samples = []
        grouped: OrderedDict[tuple[str, int | None], list[dict[str, float | None]]] = OrderedDict()
        for sample in self._samples:
            cuda_event_ms = (
                None
                if sample.start_event is None or sample.end_event is None
                else float(sample.start_event.elapsed_time(sample.end_event))
            )
            serialized = {
                "name": sample.name,
                "batch_size": sample.batch_size,
                "cpu_elapsed_ms": sample.cpu_elapsed_ms,
                "cuda_event_ms": cuda_event_ms,
            }
            samples.append(serialized)
            grouped.setdefault((sample.name, sample.batch_size), []).append(serialized)

        summaries = []
        for (name, batch_size), values in grouped.items():
            cpu_values = [float(value["cpu_elapsed_ms"]) for value in values]
            cuda_values = [
                float(value["cuda_event_ms"])
                for value in values
                if value["cuda_event_ms"] is not None
            ]
            summaries.append(
                {
                    "name": name,
                    "batch_size": batch_size,
                    "count": len(values),
                    "cpu_elapsed_ms": _summarize_ms(cpu_values),
                    "cuda_event_ms": _summarize_ms(cuda_values) if cuda_values else None,
                }
            )
        return {"samples": samples, "by_name_and_batch_size": summaries}
