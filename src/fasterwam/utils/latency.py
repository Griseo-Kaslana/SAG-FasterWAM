from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Callable, Iterator, Mapping


class LatencyRecorder:
    """Collect one synchronized overall span and nonblocking GPU component spans.

    The caller owns CUDA synchronization: bracket the complete inference request
    with ``completed_span`` and then read component event durations after that
    request has completed.  Do not use ``completed_span`` for nested phases.
    """

    def __init__(
        self,
        completion_callback: Callable[[], None] | None = None,
        event_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._metadata: dict[str, Any] = {}
        self._completion_callback = completion_callback or (lambda: None)
        self._event_factory = event_factory
        self._latency_ms: dict[str, float] = defaultdict(float)
        self._event_spans: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
        self._aggregate_components: dict[str, tuple[str, ...]] = {}

    def set_metadata(self, **metadata: Any) -> None:
        self._metadata.update(metadata)


    @contextmanager
    def completed_span(self, name: str) -> Iterator[None]:
        self._completion_callback()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._completion_callback()
            self._latency_ms[name] += (time.perf_counter() - start) * 1_000.0


    @contextmanager
    def gpu_span(self, name: str) -> Iterator[None]:
        """Mark a GPU component without synchronizing inside inference."""
        if self._event_factory is None:
            yield
            return

        start_event = self._event_factory()
        end_event = self._event_factory()
        start_event.record()
        try:
            yield
        finally:
            end_event.record()
            self._event_spans[name].append((start_event, end_event))

    @contextmanager
    def host_span(self, name: str) -> Iterator[None]:
        """Measure host-side work, such as a blocking device-to-host copy."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self._latency_ms[name] += (time.perf_counter() - start) * 1_000.0

    def aggregate_spans(self, name: str, *component_names: str) -> None:
        self._aggregate_components[name] = component_names

    def finalize(self) -> dict[str, Any]:
        for name, spans in self._event_spans.items():
            self._latency_ms[name] += sum(
                float(start_event.elapsed_time(end_event))
                for start_event, end_event in spans
            )
        for name, component_names in self._aggregate_components.items():
            self._latency_ms[name] = sum(self._latency_ms[component] for component in component_names)
        return {
            **self._metadata,
            "latency_ms": dict(self._latency_ms),
        }

def append_jsonl_record(path: str | Path, record: Mapping[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(record), sort_keys=True) + "\n")


def _summarize_values(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(fmean(values)),
        "std": float(stdev(values)) if len(values) > 1 else 0.0,
    }


def _summarize_group(records: list[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    values_by_metric: dict[str, list[float]] = defaultdict(list)
    for record in records:
        values = record.get("latency_ms", {})
        if not isinstance(values, Mapping):
            continue
        for name, value in values.items():
            if isinstance(value, (int, float)):
                values_by_metric[f"latency_ms.{name}"].append(float(value))
    return {
        metric_name: _summarize_values(values)
        for metric_name, values in sorted(values_by_metric.items())
        if values
    }


def summarize_latency_records(
    records: list[Mapping[str, Any]],
    setup_records: list[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, dict[str, float | int]]]:
    measured_records = [
        record for record in records
        if not bool(record.get("is_cold", False)) and record.get("record_type", "inference") == "inference"
    ]
    summary = {"measured": _summarize_group(measured_records)}
    if setup_records:
        summary["setup"] = _summarize_group(setup_records)
    return summary
