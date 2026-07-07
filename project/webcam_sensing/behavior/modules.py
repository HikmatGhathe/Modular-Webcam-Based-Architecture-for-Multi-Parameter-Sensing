from __future__ import annotations

import math
import queue
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from webcam_sensing.config import BehaviorConfig
from webcam_sensing.messages import BehaviorEstimateMessage, LandmarkMessage
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

@dataclass(slots=True)
class _BehaviorSample:
    timestamp: float
    valid: bool
    posture_state: str | None
    posture_score: float | None
    gaze_on_screen: bool | None
    gaze_visual_angle_deg: float | None
    distance_cm: float | None
    ear: float | None


class BehaviorModule(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: BehaviorConfig, stats: RuntimeStats):
        super().__init__(name="behavior_module", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._landmark_q = self.bus.subscribe("landmarks", maxsize=20)
        self._control_q = self.bus.subscribe("module_control", maxsize=8)
        self._enabled = True
        self._disabled_reason = "ok"
        self._samples: deque[_BehaviorSample] = deque()
        self._blink_times: deque[float] = deque()
        self._eye_closed = False
        self._closed_since = 0.0
        self._last_blink_ts = 0.0
        self._last_emit_ts = 0.0
        self._ear_recent: deque[float] = deque(maxlen=5)
        self._blink_low_thr = float(self.cfg.blink_ear_threshold)
        self._blink_high_thr = float(self.cfg.blink_ear_threshold + self.cfg.blink_hysteresis)
        self._distance_track: deque[float] = deque(maxlen=9)
        self._pitch_track: deque[tuple[float, float]] = deque()
        self._last_posture_debug: dict[str, float | str | None] = {}

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self._drain_controls()
            self.stats.set_backlog(
                self.name,
                self._landmark_q.qsize() + self._control_q.qsize(),
            )
            try:
                msg = self._landmark_q.get(timeout=0.1)
            except queue.Empty:
                continue
            self._handle_landmark(msg)
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _drain_controls(self) -> None:
        while True:
            try:
                ctrl = self._control_q.get_nowait()
                self._enabled = ctrl.behavior_enabled
                self._disabled_reason = ctrl.reason
            except queue.Empty:
                break

    def _handle_landmark(self, msg: LandmarkMessage) -> None:
        now = msg.timestamp
        if not self._enabled:
            if now - self._last_emit_ts >= self.cfg.update_sec:
                self._last_emit_ts = now
                self.bus.publish(
                    "behavior_estimates",
                    BehaviorEstimateMessage(
                        frame_index=msg.frame_index,
                        timestamp=now,
                        state="no_estimate",
                        posture_state=None,
                        posture_score=None,
                        gaze_on_screen_ratio=None,
                        blink_rate_per_min=None,
                        viewing_distance_cm=None,
                        quality=0.0,
                        reason=f"paused_by_policy:{self._disabled_reason}",
                    ),
                )
            self.stats.record_skip(self.name)
            return

        valid = (
            msg.face_present
            and msg.tracking_confidence >= self.cfg.min_tracking_confidence
            and msg.landmark_jitter <= self.cfg.max_landmark_jitter
            and msg.face_landmarks_norm is not None
        )
        if valid:
            gaze_on = self._is_gaze_on_screen(msg)
            gaze_angle = msg.gaze_visual_angle_deg
            distance_cm = self._estimate_distance(msg)
            if distance_cm is not None:
                self._distance_track.append(distance_cm)
                distance_cm = float(np.median(np.array(self._distance_track, dtype=np.float64)))
            posture_state, posture_score = self._estimate_posture(msg, now)
            ear = msg.eye_aspect_ratio
            self._update_blink(now, ear)
        else:
            gaze_on = None
            gaze_angle = None
            distance_cm = None
            posture_state = None
            posture_score = None
            ear = None

        self._samples.append(
            _BehaviorSample(
                timestamp=now,
                valid=valid,
                posture_state=posture_state,
                posture_score=posture_score,
                gaze_on_screen=gaze_on,
                gaze_visual_angle_deg=gaze_angle,
                distance_cm=distance_cm,
                ear=ear,
            )
        )
        self._trim(now)
        if now - self._last_emit_ts >= self.cfg.update_sec:
            self._last_emit_ts = now
            self.bus.publish("behavior_estimates", self._estimate_window(msg.frame_index, now))

    def _trim(self, now: float) -> None:
        horizon = max(60.0, self.cfg.window_sec + 1.0)
        while self._samples and (now - self._samples[0].timestamp) > horizon:
            self._samples.popleft()
        p_h = max(float(self.cfg.posture_baseline_sec), float(self.cfg.posture_sustain_sec)) + 1.0
        while self._pitch_track and (now - self._pitch_track[0][0]) > p_h:
            self._pitch_track.popleft()
        while self._blink_times and (now - self._blink_times[0]) > 60.0:
            self._blink_times.popleft()

    def _is_gaze_on_screen(self, msg: LandmarkMessage) -> bool | None:
        head_ok: bool | None = None
        head_relaxed: bool | None = None
        if msg.approx_yaw_deg is not None and msg.approx_pitch_deg is not None:
            ay = abs(msg.approx_yaw_deg)
            ap = abs(msg.approx_pitch_deg)
            head_ok = (
                ay <= self.cfg.gaze_yaw_thresh_deg
                and ap <= self.cfg.gaze_pitch_thresh_deg
            )
            head_relaxed = (
                ay <= self.cfg.gaze_yaw_thresh_deg * 1.25
                and ap <= self.cfg.gaze_pitch_thresh_deg * 1.25
            )

        iris_ok: bool | None = None
        iris_relaxed: bool | None = None
        gq = msg.gaze_estimate_quality
        gaze_reliable = gq is None or (
            math.isfinite(float(gq)) and float(gq) >= float(self.cfg.gaze_min_quality)
        )
        if gaze_reliable and msg.gaze_visual_angle_deg is not None:
            ga = abs(float(msg.gaze_visual_angle_deg))
            thr = float(self.cfg.gaze_on_screen_visual_angle_deg)
            iris_ok = ga <= thr
            iris_relaxed = ga <= (1.35 * thr)
        else:
            gaze_x = msg.gaze_estimate_x if msg.gaze_estimate_x is not None else msg.iris_gaze_x
            gaze_y = msg.gaze_estimate_y if msg.gaze_estimate_y is not None else msg.iris_gaze_y
            if gaze_x is not None and gaze_y is not None:
                dx = abs(gaze_x - 0.5)
                dy = abs(gaze_y - 0.5)
                iris_ok = (
                    dx <= self.cfg.gaze_iris_center_tol_x
                    and dy <= self.cfg.gaze_iris_center_tol_y
                )
                iris_relaxed = (
                    dx <= self.cfg.gaze_iris_center_tol_x * 1.35
                    and dy <= self.cfg.gaze_iris_center_tol_y * 1.35
                )

        if head_ok is None and iris_ok is None:
            return None
        # If classical gaze estimate is reliable, trust it first.
        if gaze_reliable and iris_ok is not None:
            if iris_ok:
                return True
            if head_ok is None:
                return False
            return bool(head_ok and bool(iris_relaxed))
        if head_ok is None:
            return iris_ok
        if iris_ok is None:
            return head_ok
        # Fallback fusion for non-classical or low-confidence gaze.
        return bool(iris_ok or (head_ok and bool(iris_relaxed)) or (head_ok and bool(head_relaxed)))

    @staticmethod
    def _estimate_distance(msg: LandmarkMessage) -> float | None:
        candidates: list[float] = []
        if msg.distance_pose_cm is not None and 20.0 <= msg.distance_pose_cm <= 140.0:
            candidates.append(float(msg.distance_pose_cm))
        if msg.interocular_px is not None and msg.interocular_px > 1.0:
            focal_px = float(msg.frame_width) * 0.90
            dist_iod = float((focal_px * 6.3) / msg.interocular_px)
            if 20.0 <= dist_iod <= 140.0:
                candidates.append(dist_iod)
        if not candidates:
            return None
        return float(np.median(np.array(candidates, dtype=np.float64)))

    def _estimate_posture(self, msg: LandmarkMessage, now: float) -> tuple[str | None, float | None]:
        pitch = msg.approx_pitch_deg
        if pitch is None or not math.isfinite(float(pitch)):
            self._last_posture_debug = {"state_reason": "no_pitch"}
            return "neutral", 0.0
        yaw = msg.approx_yaw_deg
        if yaw is not None and math.isfinite(float(yaw)):
            if abs(float(yaw)) > float(self.cfg.posture_yaw_guard_deg):
                self._last_posture_debug = {
                    "state_reason": "yaw_guard",
                    "yaw_deg": float(yaw),
                }
                return "neutral", 0.0

        p = float(pitch)
        self._pitch_track.append((float(now), p))
        if len(self._pitch_track) < 4:
            self._last_posture_debug = {
                "state_reason": "warmup",
                "pitch_deg": float(p),
            }
            return "neutral", 0.0

        b_h = float(max(4.0, self.cfg.posture_baseline_sec))
        s_h = float(max(1.0, self.cfg.posture_sustain_sec))
        # Build baseline from older samples, excluding the current sustain
        # window. One newest-to-oldest pass replaces three full scans; the
        # deque is time-ordered, so everything past the baseline horizon can
        # be skipped at once. All downstream aggregates are medians or
        # boolean means, so element order does not affect the results.
        baseline_vals: list[float] = []
        sustain_vals: list[float] = []
        for t, x in reversed(self._pitch_track):
            age = now - t
            if age > b_h:
                break
            if age <= s_h:
                sustain_vals.append(x)
            else:
                baseline_vals.append(x)
        if len(baseline_vals) < 4:
            baseline_vals = baseline_vals + sustain_vals
        if len(baseline_vals) < 4 or len(sustain_vals) < 3:
            self._last_posture_debug = {
                "state_reason": "insufficient_track",
                "baseline_n": float(len(baseline_vals)),
                "sustain_n": float(len(sustain_vals)),
            }
            return "neutral", 0.0

        baseline = float(np.median(np.array(baseline_vals, dtype=np.float64)))
        delta = np.array(sustain_vals, dtype=np.float64) - baseline
        if len(delta) == 0:
            self._last_posture_debug = {"state_reason": "empty_delta"}
            return "neutral", 0.0

        f_thr = float(max(1.0, self.cfg.posture_forward_pitch_deg))
        d_thr = float(max(f_thr, self.cfg.posture_downward_pitch_deg))
        n_thr = float(max(1.0, self.cfg.posture_neutral_band_deg))
        r_thr = float(np.clip(self.cfg.posture_min_ratio, 0.50, 0.95))

        ratio_fwd = float(np.mean(np.abs(delta) >= f_thr))
        # Signed downward shift from baseline (primary).
        ratio_down = float(np.mean(delta >= d_thr))
        # Absolute sustained pitch guard so long held bad posture does not re-normalize to neutral.
        sustain_arr = np.array(sustain_vals, dtype=np.float64)
        ratio_down_abs = float(np.mean(np.abs(sustain_arr) >= d_thr))
        med_abs = float(np.median(np.abs(delta)))
        med_down = float(np.median(np.maximum(delta, 0.0)))
        med_abs_pitch = float(np.median(np.abs(sustain_arr)))
        dbg = {
            "state_reason": "computed",
            "pitch_deg": float(p),
            "baseline_pitch_deg": float(baseline),
            "median_abs_delta_deg": float(med_abs),
            "median_down_delta_deg": float(med_down),
            "median_abs_pitch_deg": float(med_abs_pitch),
            "ratio_forward": float(ratio_fwd),
            "ratio_down": float(ratio_down),
            "ratio_down_abs": float(ratio_down_abs),
        }

        if max(ratio_down, ratio_down_abs) >= r_thr:
            score = float(np.clip(max(med_down, med_abs_pitch) / d_thr, 0.0, 2.0))
            dbg["state_reason"] = "looking_down"
            self._last_posture_debug = dbg
            return "looking_down", score
        if ratio_fwd >= r_thr:
            score = float(np.clip(med_abs / f_thr, 0.0, 2.0))
            dbg["state_reason"] = "forward_head"
            self._last_posture_debug = dbg
            return "forward_head", score
        if med_abs <= n_thr:
            score = float(np.clip(med_abs / max(1e-6, f_thr), 0.0, 1.0))
            dbg["state_reason"] = "neutral_band"
            self._last_posture_debug = dbg
            return "neutral", score
        score = float(np.clip(med_abs / max(1e-6, f_thr), 0.0, 2.0))
        dbg["state_reason"] = "neutral_default"
        self._last_posture_debug = dbg
        return "neutral", score

    def _update_blink(self, ts: float, ear: float | None) -> None:
        if ear is None:
            return
        self._ear_recent.append(float(ear))
        ear_f = float(np.median(np.array(self._ear_recent, dtype=np.float64)))
        low_thr, high_thr = self._blink_thresholds()

        if ear_f <= low_thr and not self._eye_closed:
            self._eye_closed = True
            self._closed_since = ts
            return
        if ear_f >= high_thr and self._eye_closed:
            dur = ts - self._closed_since
            if (
                self.cfg.min_blink_sec <= dur <= self.cfg.max_blink_sec
                and (ts - self._last_blink_ts) >= self.cfg.min_blink_interval_sec
            ):
                self._blink_times.append(ts)
                self._last_blink_ts = ts
            self._eye_closed = False

    def _blink_thresholds(self) -> tuple[float, float]:
        low = float(self.cfg.blink_ear_threshold)
        high = float(min(0.35, low + self.cfg.blink_hysteresis))
        self._blink_low_thr = low
        self._blink_high_thr = high
        return low, high

    def _estimate_window(self, frame_index: int, now: float) -> BehaviorEstimateMessage:
        w = [s for s in self._samples if s.timestamp >= now - self.cfg.window_sec]
        if len(w) < 20:
            return self._no_estimate(frame_index, now, "window_too_short")
        valid_mask = np.array([s.valid for s in w], dtype=bool)
        valid_fraction = float(np.mean(valid_mask))
        if valid_fraction < self.cfg.min_valid_fraction:
            return self._no_estimate(frame_index, now, "low_valid_fraction", quality=valid_fraction)
        v = [s for s in w if s.valid]
        gaze_h = float(np.clip(self.cfg.gaze_window_sec, 2.0, self.cfg.window_sec))
        v_gaze = [s for s in v if s.timestamp >= (now - gaze_h)]
        if not v_gaze:
            v_gaze = v
        posture = self._agg_posture(v)
        posture_score = self._agg_float([s.posture_score for s in v])
        gaze = self._agg_bool_ratio([s.gaze_on_screen for s in v_gaze])
        gaze_angle = self._agg_float([s.gaze_visual_angle_deg for s in v_gaze])
        gaze_acc2 = self._agg_bool_ratio(
            [
                (s.gaze_visual_angle_deg <= 2.0) if s.gaze_visual_angle_deg is not None else None
                for s in v_gaze
            ]
        )
        dist = self._agg_float([s.distance_cm for s in v])
        recent_blinks = [t for t in self._blink_times if (now - t) <= 60.0]
        if v:
            obs_sec = min(60.0, max(0.0, now - v[0].timestamp))
        else:
            obs_sec = 0.0
        blink_obs = float(max(3.0, self.cfg.blink_min_observation_sec))
        blink = (float(len(recent_blinks)) * 60.0 / obs_sec) if obs_sec >= blink_obs else None
        return BehaviorEstimateMessage(
            frame_index=frame_index,
            timestamp=now,
            state="ok",
            posture_state=posture,
            posture_score=posture_score,
            gaze_on_screen_ratio=gaze,
            blink_rate_per_min=blink,
            viewing_distance_cm=dist,
            quality=valid_fraction,
            reason="",
            debug={
                "valid_fraction": round(valid_fraction, 3),
                "gaze_visual_angle_deg": (round(gaze_angle, 3) if gaze_angle is not None else None),
                "gaze_acc_le_2deg": (round(gaze_acc2, 3) if gaze_acc2 is not None else None),
                "blink_obs_sec": round(obs_sec, 2),
                "blink_count_60s": int(len(recent_blinks)),
                "blink_low_thr": round(float(self._blink_low_thr), 4),
                "blink_high_thr": round(float(self._blink_high_thr), 4),
                **{
                    f"posture_{k}": (round(float(v), 3) if isinstance(v, (float, int)) and np.isfinite(float(v)) else v)
                    for k, v in self._last_posture_debug.items()
                },
            },
        )

    def _no_estimate(self, frame_index: int, ts: float, reason: str, quality: float = 0.0) -> BehaviorEstimateMessage:
        return BehaviorEstimateMessage(
            frame_index=frame_index,
            timestamp=ts,
            state="no_estimate",
            posture_state=None,
            posture_score=None,
            gaze_on_screen_ratio=None,
            blink_rate_per_min=None,
            viewing_distance_cm=None,
            quality=quality,
            reason=reason,
        )

    @staticmethod
    def _agg_float(values: list[float | None]) -> float | None:
        v = [x for x in values if x is not None and np.isfinite(x)]
        if not v:
            return None
        return float(np.median(np.array(v, dtype=np.float64)))

    @staticmethod
    def _agg_bool_ratio(values: list[bool | None]) -> float | None:
        v = [x for x in values if x is not None]
        if not v:
            return None
        return float(np.mean(np.array(v, dtype=np.float64)))

    @staticmethod
    def _agg_posture(samples: list[_BehaviorSample]) -> str | None:
        prio = {"looking_down": 2, "forward_head": 1, "neutral": 0}
        states = [s.posture_state for s in samples if s.posture_state is not None]
        if not states:
            return "neutral"
        levels = [prio[s] for s in states if s in prio]
        if not levels:
            return "neutral"
        # Use median tendency, but map back to an observed class only.
        # This avoids emitting a phantom intermediate posture state.
        arr = np.array(levels, dtype=np.float64)
        target = float(np.median(arr))
        observed = sorted(set(int(v) for v in levels))
        lvl = min(observed, key=lambda v: (abs(float(v) - target), -v))
        inv = {v: k for k, v in prio.items()}
        return inv.get(lvl, "neutral")


class BehaviorDummyModule(StoppableWorker):
    """Fallback behavior plugin for runtime swap tests."""

    def __init__(self, bus: MessageBus, cfg: BehaviorConfig, stats: RuntimeStats):
        super().__init__(name="behavior_dummy_module", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._landmark_q = self.bus.subscribe("landmarks", maxsize=12)
        self._control_q = self.bus.subscribe("module_control", maxsize=8)
        self._enabled = True
        self._reason = "ok"
        self._last_emit_ts = 0.0

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self._drain_controls()
            self.stats.set_backlog(self.name, self._landmark_q.qsize() + self._control_q.qsize())
            try:
                lm: LandmarkMessage = self._landmark_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if lm.timestamp - self._last_emit_ts < self.cfg.update_sec:
                continue
            self._last_emit_ts = lm.timestamp
            if not self._enabled:
                state = "no_estimate"
                reason = f"paused_by_policy:{self._reason}"
                posture = None
                quality = 0.0
            else:
                state = "ok"
                reason = ""
                posture = "neutral"
                quality = 1.0
            self.bus.publish(
                "behavior_estimates",
                BehaviorEstimateMessage(
                    frame_index=lm.frame_index,
                    timestamp=lm.timestamp,
                    state=state,
                    posture_state=posture,
                    posture_score=0.0 if posture else None,
                    gaze_on_screen_ratio=0.80 if posture else None,
                    blink_rate_per_min=14.0 if posture else None,
                    viewing_distance_cm=60.0 if posture else None,
                    quality=quality,
                    reason=reason,
                    debug={"plugin": "dummy"},
                ),
            )
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _drain_controls(self) -> None:
        while True:
            try:
                ctrl = self._control_q.get_nowait()
                self._enabled = ctrl.behavior_enabled
                self._reason = ctrl.reason
            except queue.Empty:
                break


