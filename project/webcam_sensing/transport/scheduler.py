from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from webcam_sensing.transport.bus import MessageBus


@dataclass(slots=True)
class QueuePolicy:
    topic: str
    default_maxsize: int = 5
    drop_oldest_on_full: bool = True
    max_hz: float | None = None


class SchedulerQueues:
    """
    Scheduler/queues facade over the in-process bus.
    It keeps queue orchestration and queue-policy decisions explicit.
    """

    def __init__(self, bus: MessageBus, policies: dict[str, QueuePolicy] | None = None):
        self._bus = bus
        self._lock = threading.Lock()
        self._policies: dict[str, QueuePolicy] = dict(policies or {})
        self._last_publish_ts: dict[str, float] = defaultdict(float)
        self._rate_limited_drops: dict[str, int] = defaultdict(int)

    def register_policy(self, policy: QueuePolicy) -> None:
        with self._lock:
            self._policies[policy.topic] = policy

    def subscribe(
        self,
        topic: str,
        maxsize: int | None = None,
        consumer: str | None = None,
    ) -> queue.Queue[Any]:
        del consumer  # kept for explicit architecture naming, no behavior impact.
        with self._lock:
            pol = self._policies.get(topic)
            eff_maxsize = int(maxsize) if maxsize is not None else int(pol.default_maxsize if pol else 5)
            drop_oldest_on_full = bool(pol.drop_oldest_on_full) if pol is not None else True
        return self._bus.subscribe(
            topic=topic,
            maxsize=max(1, eff_maxsize),
            drop_oldest_on_full=drop_oldest_on_full,
        )

    def publish(self, topic: str, message: Any) -> None:
        # Policies are registered at startup and rarely set max_hz; the
        # GIL-atomic dict read keeps unlimited topics off the lock so every
        # publish does not serialize through it. The lock still guards the
        # rate-limiter state when a max_hz policy is present.
        pol = self._policies.get(topic)
        if pol is not None and pol.max_hz is not None and pol.max_hz > 0:
            with self._lock:
                now = time.monotonic()
                min_dt = 1.0 / float(pol.max_hz)
                if (now - self._last_publish_ts[topic]) < min_dt:
                    self._rate_limited_drops[topic] += 1
                    return
                self._last_publish_ts[topic] = now
        self._bus.publish(topic=topic, message=message)

    def stats(self) -> dict[str, dict[str, int]]:
        snap = self._bus.stats()
        with self._lock:
            if self._policies:
                snap["__scheduler__"] = {
                    "published": 0,
                    "subscribers": len(self._policies),
                    "dropped": int(sum(self._rate_limited_drops.values())),
                }
        return snap
