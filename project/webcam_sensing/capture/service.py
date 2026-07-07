from __future__ import annotations

import os
import queue
import time

import cv2
import numpy as np

from webcam_sensing.config import CaptureConfig
from webcam_sensing.messages import (
    CameraControlMessage,
    CaptureQualityMessage,
    FrameMessage,
    RuntimeState,
    RuntimeStateMessage,
)
from webcam_sensing.runtime.state import CaptureTimebase, RingBuffer, RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus


class CaptureService(StoppableWorker):
    def __init__(
        self,
        bus: MessageBus,
        cfg: CaptureConfig,
        stats: RuntimeStats,
        timebase: CaptureTimebase | None = None,
    ):
        super().__init__(name="capture_service", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._timebase = timebase if timebase is not None else CaptureTimebase()
        self._camera_ctrl_q = self.bus.subscribe("camera_control", maxsize=8)
        self._runtime_q = self.bus.subscribe("runtime_state", maxsize=8)
        self._frame_intervals = RingBuffer[float](maxlen=180)
        self._last_frame_ts: float | None = None
        self._pause_until_ts = 0.0
        # Start gated until lifecycle publishes the initial runtime state.
        self._runtime_state = RuntimeState.STOPPED

    def _open_capture(self) -> cv2.VideoCapture:
        source = self.cfg.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        if os.name == "nt" and isinstance(source, int):
            # CAP_DSHOW usually starts faster on Windows webcams.
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")
        if self.cfg.frame_width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.frame_width))
        if self.cfg.frame_height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.frame_height))
        # Keep only the newest frame to reduce startup lag and preview latency.
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # MJPG must be selected BEFORE the frame rate: on Windows DSHOW the
        # FOURCC change reconfigures the stream and resets CAP_PROP_FPS back
        # to the driver default (~10 fps), which starves the rPPG frequency
        # estimate. Setting FPS last pins the sensor to the requested rate.
        if hasattr(cv2, "CAP_PROP_FOURCC"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self.cfg.desired_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(self.cfg.desired_fps))
        return cap

    def _run(self) -> None:
        cap: cv2.VideoCapture | None = None
        last_quality_ts = time.monotonic()
        try:
            while not self._stop_event.is_set():
                tic = time.perf_counter()
                self._drain_runtime_state()
                active = self._runtime_state in {
                    RuntimeState.RUNNING,
                    RuntimeState.DEGRADED,
                    RuntimeState.STARTING,
                }
                if not active:
                    if cap is not None:
                        cap.release()
                        cap = None
                        self._last_frame_ts = None
                    self.stats.record_skip(self.name)
                    time.sleep(0.02)
                    continue

                if cap is None:
                    try:
                        cap = self._open_capture()
                    except Exception:
                        self.stats.record_skip(self.name)
                        time.sleep(0.30)
                        continue
                    warmup_reads = 6
                    while warmup_reads > 0 and not self._stop_event.is_set():
                        ok, _ = cap.read()
                        if not ok:
                            break
                        warmup_reads -= 1
                    last_quality_ts = time.monotonic()
                    self._last_frame_ts = None

                self._drain_camera_controls(cap)
                if time.monotonic() < self._pause_until_ts:
                    self.stats.record_skip(self.name)
                    time.sleep(0.01)
                    continue
                ok, frame = cap.read()
                if not ok:
                    self.stats.record_skip(self.name)
                    time.sleep(0.02)
                    continue
                ts = time.monotonic()
                frame_index, ts = self._timebase.next(ts)
                msg = FrameMessage(frame_index=frame_index, timestamp=ts, frame=frame)
                self.bus.publish("frames", msg)

                if self._last_frame_ts is not None:
                    self._frame_intervals.append(ts - self._last_frame_ts)
                self._last_frame_ts = ts

                if ts - last_quality_ts >= self.cfg.quality_publish_sec:
                    self.bus.publish("capture_quality", self._build_quality_message(frame_index, ts))
                    last_quality_ts = ts

                self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)
        finally:
            if cap is not None:
                cap.release()

    def _drain_runtime_state(self) -> None:
        while True:
            try:
                msg = self._runtime_q.get_nowait()
            except queue.Empty:
                break
            if isinstance(msg, RuntimeStateMessage):
                self._runtime_state = msg.state
            elif isinstance(msg, dict) and "state" in msg:
                try:
                    self._runtime_state = RuntimeState(str(msg["state"]))
                except Exception:
                    pass

    def _drain_camera_controls(self, cap: cv2.VideoCapture | None) -> None:
        while True:
            try:
                cmd: CameraControlMessage = self._camera_ctrl_q.get_nowait()
            except queue.Empty:
                break
            c = str(cmd.command).strip().lower()
            if c == "pause":
                dur = float(max(0.0, cmd.duration_sec))
                self._pause_until_ts = max(self._pause_until_ts, time.monotonic() + dur)
            elif c == "resume":
                self._pause_until_ts = 0.0
            elif c == "set_fps" and cmd.desired_fps is not None and cap is not None:
                target = float(np.clip(float(cmd.desired_fps), 2.0, 60.0))
                try:
                    cap.set(cv2.CAP_PROP_FPS, target)
                except Exception:
                    pass

    def _build_quality_message(
        self, frame_index: int, timestamp: float
    ) -> CaptureQualityMessage:
        intervals = self._frame_intervals.as_list()
        if not intervals:
            return CaptureQualityMessage(
                timestamp=timestamp,
                effective_fps=0.0,
                jitter_ms=0.0,
                frame_index=frame_index,
            )
        dt = np.array(intervals, dtype=np.float64)
        fps = float(1.0 / np.mean(dt))
        jitter_ms = float(np.std(dt) * 1000.0)
        return CaptureQualityMessage(
            timestamp=timestamp,
            effective_fps=fps,
            jitter_ms=jitter_ms,
            frame_index=frame_index,
        )
