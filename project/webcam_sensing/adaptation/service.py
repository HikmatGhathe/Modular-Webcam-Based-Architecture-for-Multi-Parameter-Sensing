from __future__ import annotations

import queue
import time

from webcam_sensing.config import AdaptationConfig
from webcam_sensing.messages import (
    BehaviorEstimateMessage,
    CaptureQualityMessage,
    FeedbackEventMessage,
    FeedbackMessage,
    ModuleControlMessage,
    PromptCommandMessage,
    RPPGEstimateMessage,
)
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

class AdaptationEngine(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: AdaptationConfig, stats: RuntimeStats):
        super().__init__(name="adaptation_engine", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._rppg_q = self.bus.subscribe("rppg_estimates", maxsize=20)
        self._behavior_q = self.bus.subscribe("behavior_estimates", maxsize=20)
        self._hr_persist = 0
        self._posture_persist = 0
        self._eye_persist = 0
        self._latest_rppg: RPPGEstimateMessage | None = None
        self._latest_behavior: BehaviorEstimateMessage | None = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._rppg_q.qsize() + self._behavior_q.qsize())
            handled = False
            try:
                r = self._rppg_q.get(timeout=0.05)
                self._latest_rppg = r
                self._update_hr(r)
                handled = True
            except queue.Empty:
                pass
            try:
                b = self._behavior_q.get(timeout=0.05)
                self._latest_behavior = b
                self._update_behavior(b)
                handled = True
            except queue.Empty:
                pass
            if handled:
                self._emit_prompt_command(time.monotonic())
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _update_hr(self, r: RPPGEstimateMessage) -> None:
        if r.state == "ok" and r.heart_rate_bpm is not None:
            if r.heart_rate_bpm < self.cfg.hr_low_bpm or r.heart_rate_bpm > self.cfg.hr_high_bpm:
                self._hr_persist += 1
                return
        self._hr_persist = 0

    def _update_behavior(self, b: BehaviorEstimateMessage) -> None:
        if b.state != "ok":
            self._posture_persist = 0
            self._eye_persist = 0
            return
        if b.posture_state in {"forward_head", "looking_down"}:
            self._posture_persist += 1
        else:
            self._posture_persist = 0
        eye_cond = (
            b.blink_rate_per_min is not None
            and b.viewing_distance_cm is not None
            and b.gaze_on_screen_ratio is not None
            and b.blink_rate_per_min < self.cfg.min_blink_rate_per_min
            and b.viewing_distance_cm < self.cfg.max_viewing_distance_close_cm
            and b.gaze_on_screen_ratio > self.cfg.min_gaze_ratio_for_eye_strain
        )
        if eye_cond:
            self._eye_persist += 1
        else:
            self._eye_persist = 0

    def _emit_prompt_command(self, now: float) -> None:
        candidates: list[tuple[int, FeedbackMessage]] = []
        if self._hr_persist >= self.cfg.persistence_windows and self._latest_rppg is not None:
            hr = self._latest_rppg.heart_rate_bpm
            q = self._latest_rppg.quality_db
            if hr is not None:
                candidates.append(
                    (
                        3,
                        FeedbackMessage(
                            timestamp=now,
                            level="prompt",
                            text="Heart-rate out of range",
                            details=f"Sustained reliable HR: {hr:.1f} bpm (quality {q:.1f} dB).",
                            category="hr",
                        ),
                    )
                )
        if self._posture_persist >= self.cfg.persistence_windows and self._latest_behavior is not None:
            posture = self._latest_behavior.posture_state or "non-neutral"
            if posture == "looking_down":
                posture_hint = "Raise the screen and reduce sustained neck flexion."
            else:
                posture_hint = "Sit back and reset neck/shoulders."
            candidates.append(
                (
                    2,
                    FeedbackMessage(
                        timestamp=now,
                        level="prompt",
                        text="Posture reminder",
                        details=f"Sustained posture state: {posture}. {posture_hint}",
                        category="posture",
                    ),
                )
            )
        if self._eye_persist >= self.cfg.persistence_windows and self._latest_behavior is not None:
            b = self._latest_behavior
            candidates.append(
                (
                    1,
                    FeedbackMessage(
                        timestamp=now,
                        level="prompt",
                        text="Eye-strain prevention break",
                        details=(
                            f"Low blink ({(b.blink_rate_per_min or 0.0):.0f}/min), "
                            f"close distance ({(b.viewing_distance_cm or 0.0):.0f} cm), "
                            f"high gaze ({(b.gaze_on_screen_ratio or 0.0)*100:.0f}%)."
                        ),
                        category="vision",
                    ),
                )
            )
        if not candidates:
            return
        prio, winner = max(candidates, key=lambda x: x[0])
        self.bus.publish(
            "feedback_events",
            FeedbackEventMessage(timestamp=now, priority=int(prio), feedback=winner),
        )


class PromptScheduler(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: AdaptationConfig, stats: RuntimeStats):
        super().__init__(name="prompt_scheduler", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._event_q = self.bus.subscribe("feedback_events", maxsize=20)
        self._last_prompt_ts = 0.0

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self.stats.set_backlog(self.name, self._event_q.qsize())
            try:
                first: FeedbackEventMessage = self._event_q.get(timeout=0.1)
            except queue.Empty:
                continue
            pending = [first]
            while True:
                try:
                    pending.append(self._event_q.get_nowait())
                except queue.Empty:
                    break
            now = time.monotonic()
            if now - self._last_prompt_ts < self.cfg.prompt_cooldown_sec:
                self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)
                continue
            winner = max(pending, key=lambda x: x.priority)
            self.bus.publish(
                "prompt_commands",
                PromptCommandMessage(
                    timestamp=now,
                    priority=winner.priority,
                    feedback=winner.feedback,
                    source=winner.source,
                ),
            )
            self._last_prompt_ts = now
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)


class TranslationAdapter(StoppableWorker):
    def __init__(self, bus: MessageBus, _cfg: AdaptationConfig, stats: RuntimeStats):
        super().__init__(name="translation_adapter", stats=stats, health_bus=bus)
        self.bus = bus
        self._prompt_q = self.bus.subscribe("prompt_commands", maxsize=20)
        self._ctrl_q = self.bus.subscribe("module_control", maxsize=8)
        self._cq_q = self.bus.subscribe("capture_quality", maxsize=8)
        self._rppg_q = self.bus.subscribe("rppg_estimates", maxsize=8)
        self._behavior_q = self.bus.subscribe("behavior_estimates", maxsize=8)
        self._latest_ctrl: ModuleControlMessage | None = None
        self._latest_cq: CaptureQualityMessage | None = None
        self._latest_rppg: RPPGEstimateMessage | None = None
        self._latest_behavior: BehaviorEstimateMessage | None = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self._drain_context()
            self.stats.set_backlog(
                self.name,
                self._prompt_q.qsize()
                + self._ctrl_q.qsize()
                + self._cq_q.qsize()
                + self._rppg_q.qsize()
                + self._behavior_q.qsize(),
            )
            try:
                cmd: PromptCommandMessage = self._prompt_q.get(timeout=0.1)
            except queue.Empty:
                continue
            self.bus.publish("feedback", self._translate_feedback(cmd))
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _drain_context(self) -> None:
        while True:
            try:
                self._latest_ctrl = self._ctrl_q.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                self._latest_cq = self._cq_q.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                self._latest_rppg = self._rppg_q.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                self._latest_behavior = self._behavior_q.get_nowait()
            except queue.Empty:
                break

    def _translate_feedback(self, cmd: PromptCommandMessage) -> FeedbackMessage:
        src = cmd.feedback
        fragments: list[str] = []
        if self._latest_ctrl is not None:
            fragments.append(f"policy={self._latest_ctrl.reason}")
        if self._latest_cq is not None:
            fragments.append(
                f"capture={self._latest_cq.effective_fps:.1f}fps/{self._latest_cq.jitter_ms:.1f}ms"
            )
        if self._latest_rppg is not None:
            if self._latest_rppg.state == "ok" and self._latest_rppg.heart_rate_bpm is not None:
                fragments.append(
                    f"hr={self._latest_rppg.heart_rate_bpm:.1f}bpm@{self._latest_rppg.quality_db:.1f}dB"
                )
            else:
                fragments.append(f"hr={self._latest_rppg.state}:{self._latest_rppg.reason}")
        if self._latest_behavior is not None:
            fragments.append(f"behavior={self._latest_behavior.state}:{self._latest_behavior.reason}")
        details = src.details.strip()
        if fragments:
            ctx = "; ".join(fragments)
            details = f"{details} [ctx: {ctx}]" if details else f"[ctx: {ctx}]"
        return FeedbackMessage(
            timestamp=cmd.timestamp,
            level=src.level,
            text=src.text,
            details=details,
            category=src.category,
        )


