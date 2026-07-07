from __future__ import annotations

import queue
import time

from webcam_sensing.config import PolicyConfig
from webcam_sensing.messages import CaptureQualityMessage, ModuleControlMessage
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

class PolicyController(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: PolicyConfig, stats: RuntimeStats):
        super().__init__(name="policy_controller", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._cq_q = self.bus.subscribe("capture_quality", maxsize=10)
        self._lm_q = self.bus.subscribe("landmarks", maxsize=10)
        self._latest_cq: CaptureQualityMessage | None = None
        self._last_face_ts: float = 0.0
        self._last_control: ModuleControlMessage | None = None

    def _run(self) -> None:
        last_publish = 0.0
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._cq_q.qsize() + self._lm_q.qsize())
            self._drain_inputs()
            now = time.monotonic()
            if now - last_publish >= self.cfg.publish_sec:
                ctrl = self._build_control(now)
                if self._should_publish(ctrl):
                    self.bus.publish("lifecycle_commands", ctrl)
                    self._last_control = ctrl
                last_publish = now
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)
            time.sleep(0.02)

    def _drain_inputs(self) -> None:
        while True:
            try:
                self._latest_cq = self._cq_q.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                lm = self._lm_q.get_nowait()
                if lm.face_present:
                    self._last_face_ts = lm.timestamp
            except queue.Empty:
                break

    def _build_control(self, now: float) -> ModuleControlMessage:
        face_recent = (now - self._last_face_ts) <= self.cfg.face_timeout_sec
        fps_ok = (
            self._latest_cq is not None
            and self._latest_cq.effective_fps >= self.cfg.min_fps_for_rppg
        )
        jitter_ok = (
            self._latest_cq is not None
            and self._latest_cq.jitter_ms <= self.cfg.max_jitter_ms_for_rppg
        )
        rppg_enabled = bool(face_recent and fps_ok and jitter_ok)
        behavior_enabled = bool(face_recent)

        reason = "ok"
        if not face_recent:
            reason = "no_face_detected_recently"
        elif not fps_ok:
            reason = "low_capture_fps"
        elif not jitter_ok:
            reason = "high_capture_jitter"

        return ModuleControlMessage(
            timestamp=now,
            rppg_enabled=rppg_enabled,
            behavior_enabled=behavior_enabled,
            reason=reason,
        )

    def _should_publish(self, ctrl: ModuleControlMessage) -> bool:
        prev = self._last_control
        if prev is None:
            return True
        return (
            prev.rppg_enabled != ctrl.rppg_enabled
            or prev.behavior_enabled != ctrl.behavior_enabled
            or prev.reason != ctrl.reason
        )


