from __future__ import annotations

import queue
import threading
from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from typing import Any


@dataclass(slots=True)
class _Subscriber:
    subscriber_id: int
    q: queue.Queue[Any]
    drop_oldest_on_full: bool = True
    dropped: int = 0


class StreamBus:
    def __init__(self):
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[_Subscriber]] = defaultdict(list)
        self._published: dict[str, int] = defaultdict(int)
        self._id_gen = count(start=1)

    def subscribe(
        self,
        topic: str,
        maxsize: int = 5,
        drop_oldest_on_full: bool = True,
    ) -> queue.Queue[Any]:
        if maxsize <= 0:
            raise ValueError("maxsize must be > 0")
        sub = _Subscriber(
            subscriber_id=next(self._id_gen),
            q=queue.Queue(maxsize=maxsize),
            drop_oldest_on_full=bool(drop_oldest_on_full),
        )
        with self._lock:
            self._subscribers[topic].append(sub)
        return sub.q

    def publish(self, topic: str, message: Any) -> None:
        with self._lock:
            subs = list(self._subscribers.get(topic, []))
            self._published[topic] += 1
        for sub in subs:
            try:
                sub.q.put_nowait(message)
            except queue.Full:
                if sub.drop_oldest_on_full:
                    try:
                        sub.q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        sub.q.put_nowait(message)
                    except queue.Full:
                        pass
                sub.dropped += 1

    def stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            topics = set(self._subscribers.keys()) | set(self._published.keys())
            snapshot: dict[str, dict[str, int]] = {}
            for topic in topics:
                subs = self._subscribers.get(topic, [])
                snapshot[topic] = {
                    "published": self._published.get(topic, 0),
                    "subscribers": len(subs),
                    "dropped": sum(s.dropped for s in subs),
                }
        return snapshot


# Backward-compatible alias used by protocol type annotations.
MessageBus = StreamBus
