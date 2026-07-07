from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

from webcam_sensing.messages import WorkerHealthMessage

if TYPE_CHECKING:
    from webcam_sensing.runtime.state import RuntimeStats
    from webcam_sensing.transport.protocols import MessageBus


class StoppableWorker:
    def __init__(
        self,
        name: str,
        stats: RuntimeStats,
        health_bus: MessageBus | None = None,
    ):
        self.name = name
        self.stats = stats
        self._health_bus = health_bus
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._thread_main, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout=timeout)

    def _publish_health(self, status: str, detail: str = "") -> None:
        if self._health_bus is None:
            return
        try:
            self._health_bus.publish(
                "worker_health",
                WorkerHealthMessage(
                    timestamp=time.monotonic(),
                    worker_name=self.name,
                    status=status,
                    detail=detail,
                ),
            )
        except Exception:
            # Never fail worker execution because of health telemetry.
            pass

    def _thread_main(self) -> None:
        self._publish_health("starting")
        try:
            self._publish_health("running")
            self._run()
            self._publish_health("stopped")
        except Exception as exc:
            self._publish_health("failed", detail=str(exc))
            raise

    def _run(self) -> None:
        raise NotImplementedError
