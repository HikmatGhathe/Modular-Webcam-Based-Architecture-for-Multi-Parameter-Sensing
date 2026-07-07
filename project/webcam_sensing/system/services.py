from __future__ import annotations

import csv
import json
import os
import queue
import time
from typing import Any

import cv2

from webcam_sensing.config import DiagnosticsConfig, ExportConfig, MonitorConfig, UserLoopConfig
from webcam_sensing.messages import (
    CameraControlMessage,
    FeedbackMessage,
    FrameMessage,
    MonitorMessage,
    PrivacyPolicyMessage,
    UserStateMessage,
)
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

class PrivacyPolicyManager(StoppableWorker):
    """
    Explicit privacy/diagnostics policy component.
    Publishes policy state and accepts optional local policy commands.
    """

    def __init__(self, bus: MessageBus, cfg: DiagnosticsConfig, stats: RuntimeStats):
        super().__init__(name="privacy_policy_manager", stats=stats, health_bus=bus)
        self.bus = bus
        self._policy_q = self.bus.subscribe("privacy_commands", maxsize=8)
        self._diagnostics_enabled = bool(cfg.enabled)
        self._duration_sec = float(max(0.0, cfg.duration_sec))

    def _run(self) -> None:
        last_publish = 0.0
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._policy_q.qsize())
            self._drain_commands()
            now = time.monotonic()
            if (now - last_publish) >= 2.0:
                self.bus.publish("privacy_policy", self._build_policy(now))
                last_publish = now
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)
            time.sleep(0.05)

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd = self._policy_q.get_nowait()
            except queue.Empty:
                break
            if isinstance(cmd, dict):
                if "diagnostics_enabled" in cmd:
                    self._diagnostics_enabled = bool(cmd["diagnostics_enabled"])
                if "duration_sec" in cmd:
                    self._duration_sec = float(max(0.0, float(cmd["duration_sec"])))

    def _build_policy(self, now: float) -> PrivacyPolicyMessage:
        text = (
            "No raw video by default; diagnostics capture is explicit opt-in and time-limited."
        )
        return PrivacyPolicyMessage(
            timestamp=now,
            diagnostics_enabled=self._diagnostics_enabled,
            diagnostics_opt_in=True,
            raw_video_storage_default=False,
            diagnostics_duration_sec=self._duration_sec,
            policy_text=text,
        )


class UserBehaviorLoop(StoppableWorker):
    """
    Explicit user loop service. Converts prompts to user-state events and
    optionally emits camera-control commands. Disabled by default to avoid
    changing rPPG behavior.
    """

    def __init__(self, bus: MessageBus, cfg: UserLoopConfig, stats: RuntimeStats):
        super().__init__(name="user_behavior_loop", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._feedback_q = self.bus.subscribe("feedback", maxsize=20)
        self._last_feedback: FeedbackMessage | None = None
        self._last_emit_ts = 0.0

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._feedback_q.qsize())
            handled = False
            try:
                fb: FeedbackMessage = self._feedback_q.get(timeout=0.1)
                self._last_feedback = fb
                handled = True
                self._emit_user_state(time.monotonic(), fb)
                self._maybe_emit_camera_control(fb)
            except queue.Empty:
                pass
            now = time.monotonic()
            if (now - self._last_emit_ts) >= max(0.5, self.cfg.publish_sec):
                self._emit_user_state(now, self._last_feedback)
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)
            if not handled:
                time.sleep(0.02)

    def _emit_user_state(self, now: float, fb: FeedbackMessage | None) -> None:
        if fb is None:
            msg = UserStateMessage(
                timestamp=now,
                state="neutral",
                reason="no_prompt",
                recent_prompt_category="",
            )
        else:
            msg = UserStateMessage(
                timestamp=now,
                state="adapting" if fb.level == "prompt" else "neutral",
                reason=fb.text,
                recent_prompt_category=fb.category or "",
            )
        self.bus.publish("user_state", msg)
        self._last_emit_ts = now

    def _maybe_emit_camera_control(self, fb: FeedbackMessage) -> None:
        if not self.cfg.enable_camera_commands:
            return
        if fb.category != "vision":
            return
        pause_sec = float(max(0.0, self.cfg.pause_on_eye_prompt_sec))
        if pause_sec <= 0.0:
            return
        self.bus.publish(
            "camera_control",
            CameraControlMessage(
                timestamp=time.monotonic(),
                command="pause",
                duration_sec=pause_sec,
                reason="eye_strain_break_prompt",
            ),
        )


class RuntimeMonitor(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: MonitorConfig, stats: RuntimeStats):
        super().__init__(name="runtime_monitor", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._shared_stats = stats

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            snapshot = {"bus": self.bus.stats(), "modules": self._shared_stats.snapshot()}
            self.bus.publish("monitor", MonitorMessage(timestamp=time.monotonic(), stats=snapshot))
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)
            time.sleep(self.cfg.publish_sec)


class DiagnosticsRecorder(StoppableWorker):
    """
    Explicit opt-in, time-limited diagnostics capture.
    Disabled by default unless --enable-diagnostics is provided.
    """

    def __init__(
        self,
        bus: MessageBus,
        cfg: DiagnosticsConfig,
        stats: RuntimeStats,
    ):
        super().__init__(name="diagnostics_recorder", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._frame_q = self.bus.subscribe("frames", maxsize=10)
        self._start_ts: float | None = None
        self._writer: cv2.VideoWriter | None = None
        self._file_path: str = ""

    def _run(self) -> None:
        if not self.cfg.enabled:
            return
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._frame_q.qsize())
            try:
                msg: FrameMessage = self._frame_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._start_ts is None:
                self._start_ts = msg.timestamp
                ts = time.strftime("%Y%m%d_%H%M%S")
                self._file_path = os.path.join(
                    self.cfg.output_dir, f"{self.cfg.filename_prefix}_{ts}.mp4"
                )
                h, w = msg.frame.shape[:2]
                self._writer = cv2.VideoWriter(
                    self._file_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    max(5.0, float(self.cfg.target_fps)),
                    (w, h),
                )
                self.bus.publish(
                    "feedback",
                    FeedbackMessage(
                        timestamp=msg.timestamp,
                        level="info",
                        text="Diagnostics recording enabled",
                        details=f"Saving to {self._file_path}",
                        category="privacy",
                    ),
                )

            elapsed = msg.timestamp - (self._start_ts or msg.timestamp)
            if elapsed > self.cfg.duration_sec:
                self.bus.publish(
                    "feedback",
                    FeedbackMessage(
                        timestamp=msg.timestamp,
                        level="info",
                        text="Diagnostics recording stopped",
                        details=f"Reached time limit ({self.cfg.duration_sec:.0f}s).",
                        category="privacy",
                    ),
                )
                break

            if self._writer is not None:
                self._writer.write(msg.frame)
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

        if self._writer is not None:
            self._writer.release()


class MetricsExporter(StoppableWorker):
    """Persist runtime monitor snapshots for evaluation and reproducibility."""

    def __init__(self, bus: MessageBus, cfg: ExportConfig, stats: RuntimeStats):
        super().__init__(name="metrics_exporter", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._monitor_q = self.bus.subscribe("monitor", maxsize=10)
        self._jsonl_path = os.path.join(self.cfg.output_dir, "monitor_snapshots.jsonl")
        self._modules_csv_path = os.path.join(self.cfg.output_dir, "module_metrics.csv")
        self._bus_csv_path = os.path.join(self.cfg.output_dir, "bus_metrics.csv")
        self._jsonl_file: Any = None
        self._latest_msg: MonitorMessage | None = None
        self._last_jsonl_flush_ts: float = 0.0
        self._last_csv_write_ts: float = 0.0
        self._jsonl_flush_sec: float = 1.0
        self._csv_write_sec: float = 2.0

    def _run(self) -> None:
        if not self.cfg.enabled:
            return
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        self._jsonl_file = open(self._jsonl_path, "a", encoding="utf-8")
        self._last_jsonl_flush_ts = time.monotonic()
        self._last_csv_write_ts = self._last_jsonl_flush_ts
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._monitor_q.qsize())
            try:
                msg: MonitorMessage = self._monitor_q.get(timeout=0.2)
            except queue.Empty:
                continue

            self._latest_msg = msg
            self._jsonl_file.write(json.dumps({"timestamp": msg.timestamp, "stats": msg.stats}) + "\n")
            now = time.monotonic()
            if (now - self._last_jsonl_flush_ts) >= self._jsonl_flush_sec:
                self._jsonl_file.flush()
                self._last_jsonl_flush_ts = now
            if (now - self._last_csv_write_ts) >= self._csv_write_sec:
                self._write_csv_snapshots(msg)
                self._last_csv_write_ts = now
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

        if self._jsonl_file is not None:
            if self._latest_msg is not None:
                self._write_csv_snapshots(self._latest_msg)
            self._jsonl_file.flush()
            self._jsonl_file.close()

    def _write_csv_snapshots(self, msg: MonitorMessage) -> None:
        modules = msg.stats.get("modules", {})
        bus_stats = msg.stats.get("bus", {})

        # Write to a temp file and atomically replace, so readers polling the
        # CSVs never observe a truncated file mid-rewrite.
        tmp_modules = self._modules_csv_path + ".tmp"
        tmp_bus = self._bus_csv_path + ".tmp"
        with open(tmp_modules, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "module",
                    "processed",
                    "skipped",
                    "avg_latency_ms",
                    "max_latency_ms",
                    "last_latency_ms",
                    "queue_backlog",
                ]
            )
            for name, m in sorted(modules.items()):
                w.writerow(
                    [
                        name,
                        m.get("processed", 0.0),
                        m.get("skipped", 0.0),
                        m.get("avg_latency_ms", 0.0),
                        m.get("max_latency_ms", 0.0),
                        m.get("last_latency_ms", 0.0),
                        m.get("queue_backlog", 0.0),
                    ]
                )

        os.replace(tmp_modules, self._modules_csv_path)

        with open(tmp_bus, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["topic", "published", "subscribers", "dropped"])
            for topic, b in sorted(bus_stats.items()):
                w.writerow(
                    [
                        topic,
                        b.get("published", 0),
                        b.get("subscribers", 0),
                        b.get("dropped", 0),
                    ]
                )
        os.replace(tmp_bus, self._bus_csv_path)


