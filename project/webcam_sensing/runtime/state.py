from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Deque, Generic, TypeVar


T = TypeVar("T")


class RingBuffer(Generic[T]):
    def __init__(self, maxlen: int):
        if maxlen <= 0:
            raise ValueError("maxlen must be > 0")
        self._data: Deque[T] = deque(maxlen=maxlen)

    def append(self, value: T) -> None:
        self._data.append(value)

    def as_list(self) -> list[T]:
        return list(self._data)


class CaptureTimebase:
    """Shared frame id/timestamp generator for capture service."""

    def __init__(self):
        self._frame_index = 0

    def next(self, timestamp: float) -> tuple[int, float]:
        idx = self._frame_index
        self._frame_index += 1
        return idx, float(timestamp)


class RuntimeStats:
    def __init__(self):
        self._lock = threading.Lock()
        self._modules: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "processed": 0.0,
                "skipped": 0.0,
                "latency_sum_ms": 0.0,
                "latency_max_ms": 0.0,
                "last_latency_ms": 0.0,
                "queue_backlog": 0.0,
            }
        )

    def record_latency(self, module: str, latency_ms: float) -> None:
        with self._lock:
            m = self._modules[module]
            m["processed"] += 1.0
            m["latency_sum_ms"] += float(latency_ms)
            m["last_latency_ms"] = float(latency_ms)
            if latency_ms > m["latency_max_ms"]:
                m["latency_max_ms"] = float(latency_ms)

    def record_skip(self, module: str) -> None:
        with self._lock:
            self._modules[module]["skipped"] += 1.0

    def set_backlog(self, module: str, backlog: int) -> None:
        with self._lock:
            self._modules[module]["queue_backlog"] = float(max(0, backlog))

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            out: dict[str, dict[str, float]] = {}
            for name, m in self._modules.items():
                processed = max(1.0, m["processed"])
                out[name] = {
                    "processed": float(m["processed"]),
                    "skipped": float(m["skipped"]),
                    "avg_latency_ms": float(m["latency_sum_ms"] / processed),
                    "max_latency_ms": float(m["latency_max_ms"]),
                    "last_latency_ms": float(m["last_latency_ms"]),
                    "queue_backlog": float(m["queue_backlog"]),
                }
        return out
