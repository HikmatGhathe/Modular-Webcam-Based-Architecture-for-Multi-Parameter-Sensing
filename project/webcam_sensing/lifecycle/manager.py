from __future__ import annotations

import queue
import time

from webcam_sensing.config import LifecycleConfig
from webcam_sensing.messages import (
    ModuleControlMessage,
    RuntimeCommandMessage,
    RuntimeState,
    RuntimeStateMessage,
    WorkerHealthMessage,
)
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

class LifecycleManager(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: LifecycleConfig, stats: RuntimeStats):
        super().__init__(name="lifecycle_manager", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._lifecycle_q = self.bus.subscribe("lifecycle_commands", maxsize=12)
        self._runtime_q = self.bus.subscribe("runtime_commands", maxsize=8)
        self._health_q = self.bus.subscribe("worker_health", maxsize=30)
        self._latest: ModuleControlMessage | None = None
        self._last_published: ModuleControlMessage | None = None
        self._last_publish_ts = 0.0
        self._last_runtime_state: RuntimeStateMessage | None = None
        self._last_runtime_state_ts = 0.0
        self._manual_paused = bool(cfg.start_paused)
        self._failed_worker: str | None = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(
                self.name,
                self._lifecycle_q.qsize() + self._runtime_q.qsize() + self._health_q.qsize(),
            )
            self._drain_worker_health()
            self._drain_runtime_commands()
            try:
                self._latest = self._lifecycle_q.get(timeout=0.1)
            except queue.Empty:
                pass

            now = time.monotonic()
            eff_ctrl: ModuleControlMessage | None = None
            if self._manual_paused:
                eff_ctrl = ModuleControlMessage(
                    timestamp=now,
                    rppg_enabled=False,
                    behavior_enabled=False,
                    reason="manual_stop",
                )
            elif self._failed_worker is not None:
                eff_ctrl = ModuleControlMessage(
                    timestamp=now,
                    rppg_enabled=False,
                    behavior_enabled=False,
                    reason=f"worker_failed:{self._failed_worker}",
                )
            elif self._latest is not None:
                eff_ctrl = ModuleControlMessage(
                    timestamp=now,
                    rppg_enabled=self._latest.rppg_enabled,
                    behavior_enabled=self._latest.behavior_enabled,
                    reason=self._latest.reason,
                )
            if eff_ctrl is not None and self._should_publish(eff_ctrl, now):
                self.bus.publish("module_control", eff_ctrl)
                self._last_published = eff_ctrl
                self._last_publish_ts = now
            rstate = self._build_runtime_state(now)
            if self._should_publish_runtime_state(rstate, now):
                self.bus.publish("runtime_state", rstate)
                self._last_runtime_state = rstate
                self._last_runtime_state_ts = now
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _drain_runtime_commands(self) -> None:
        while True:
            try:
                cmd = self._runtime_q.get_nowait()
            except queue.Empty:
                break
            action: str | None = None
            if isinstance(cmd, RuntimeCommandMessage):
                action = str(cmd.action).strip().lower()
            elif isinstance(cmd, dict) and "action" in cmd:
                action = str(cmd["action"]).strip().lower()
            if action in {"stop", "pause"}:
                self._manual_paused = True
            elif action in {"start", "resume"}:
                self._manual_paused = False

    def _drain_worker_health(self) -> None:
        while True:
            try:
                msg: WorkerHealthMessage = self._health_q.get_nowait()
            except queue.Empty:
                break
            if msg.status == "failed" and msg.worker_name != self.name:
                self._failed_worker = str(msg.worker_name)

    def _should_publish(self, ctrl: ModuleControlMessage, now: float) -> bool:
        prev = self._last_published
        if prev is None:
            return True
        if (
            prev.rppg_enabled != ctrl.rppg_enabled
            or prev.behavior_enabled != ctrl.behavior_enabled
            or prev.reason != ctrl.reason
        ):
            return True
        return (now - self._last_publish_ts) >= max(0.2, self.cfg.heartbeat_sec)

    def _build_runtime_state(self, now: float) -> RuntimeStateMessage:
        if self._manual_paused:
            state = RuntimeState.STOPPED
            reason = "manual_stop"
        elif self._failed_worker is not None:
            state = RuntimeState.FAILED
            reason = f"worker_failed:{self._failed_worker}"
        elif self._latest is None:
            state = RuntimeState.RUNNING
            reason = "runtime_active"
        elif self._latest.reason == "ok":
            state = RuntimeState.RUNNING
            reason = "ok"
        else:
            state = RuntimeState.DEGRADED
            reason = self._latest.reason
        return RuntimeStateMessage(timestamp=now, state=state, reason=reason)

    def _should_publish_runtime_state(self, msg: RuntimeStateMessage, now: float) -> bool:
        prev = self._last_runtime_state
        if prev is None:
            return True
        if prev.state != msg.state or prev.reason != msg.reason:
            return True
        return (now - self._last_runtime_state_ts) >= max(0.2, self.cfg.heartbeat_sec)


