from __future__ import annotations

import queue
from typing import Any, Protocol


class MessageBus(Protocol):
    def publish(self, topic: str, message: Any) -> None:
        ...

    def subscribe(
        self,
        topic: str,
        maxsize: int = 5,
        drop_oldest_on_full: bool = True,
    ) -> queue.Queue[Any]:
        ...

    def stats(self) -> dict[str, dict[str, int]]:
        ...


class WorkerFactory(Protocol):
    def __call__(self, bus: MessageBus, cfg: Any, stats: Any) -> Any:
        ...
