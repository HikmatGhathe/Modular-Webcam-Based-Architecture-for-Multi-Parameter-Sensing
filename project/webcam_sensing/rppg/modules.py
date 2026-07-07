from __future__ import annotations

import math
import queue
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.signal import butter, filtfilt, periodogram
from scipy.sparse.linalg import spsolve


# ROI stream names, matching the polygons published by the feature extractor
# and the patch set used by the benchmark evaluation.
ROI_NAMES = ("forehead", "left_cheek", "right_cheek")


@lru_cache(maxsize=8)
def _butter_band_coeffs(low: float, high: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass Butterworth design, cached: the normalized band edges repeat
    every update, so the filter only needs to be designed once per band."""
    return butter(order, [low, high], btype="band")


@lru_cache(maxsize=4)
def _detrend_operator(n: int, lam: float) -> sparse.csc_matrix:
    """Smoothness-priors detrend operator I + lam^2 * D^T D, cached by window
    length: assembling the sparse matrices dominates the 1 Hz update cost and
    the window length is constant in steady state. The spsolve call itself is
    unchanged, so detrend outputs stay bit-identical."""
    i_mat = sparse.eye(n, format="csc")
    d_mat = sparse.diags(
        diagonals=[np.ones(n), -2.0 * np.ones(n), np.ones(n)],
        offsets=[0, 1, 2],
        shape=(n - 2, n),
        format="csc",
    )
    return i_mat + (lam * lam) * (d_mat.T @ d_mat)

from webcam_sensing.config import RPPGConfig
from webcam_sensing.messages import FrameMessage, LandmarkMessage, RPPGEstimateMessage
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

@dataclass(slots=True)
class _RPPGSample:
    timestamp: float
    patch_rgb: dict[str, np.ndarray | None]
    yaw_deg: float | None
    valid: bool


class RPPGPOSModule(StoppableWorker):
    def __init__(self, bus: MessageBus, cfg: RPPGConfig, stats: RuntimeStats):
        super().__init__(name="rppg_pos_module", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._frame_q = self.bus.subscribe("frames", maxsize=8)
        self._landmark_q = self.bus.subscribe("landmarks", maxsize=8)
        self._control_q = self.bus.subscribe("module_control", maxsize=8)
        self._enabled = True
        self._disabled_reason = "ok"
        self._frame_cache: dict[int, np.ndarray] = {}
        self._frame_order: deque[int] = deque()
        # 2 s at 30 fps: landmarks trail their frame by well under this after
        # the feature extractor keeps up; consumed indices are evicted eagerly
        # in _handle_landmarks, so this cap only bounds the no-landmarks case.
        self._max_cached_frames = 60
        self._samples: deque[_RPPGSample] = deque()
        self._last_emit_ts = 0.0
        self._last_hr_bpm: float | None = None
        self._last_hr_ts: float | None = None
        self._last_hr_q_db: float = 0.0
        self._hr_smooth: float | None = None
        self._prev_peak_hr: float | None = None
        self._last_track_ts: float | None = None

    def _run(self) -> None:
        # The frame stream is the natural clock: block on it instead of
        # polling with short timeouts and a 2 ms idle sleep, which forced
        # constant wakeups that preempted the CPU-bound feature thread.
        # Landmarks trail their frame, so a non-blocking drain after the
        # frame wait keeps the frame/landmark re-join cache short.
        # Latency is recorded per handled message (timer starts after the
        # dequeue), so avg_latency_ms now measures work, not queue waiting.
        while not self._stop_event.is_set():
            self._drain_controls()
            self.stats.set_backlog(
                self.name,
                self._frame_q.qsize()
                + self._landmark_q.qsize()
                + self._control_q.qsize(),
            )
            tic: float | None = None
            try:
                msg = self._frame_q.get(timeout=0.05)
                tic = time.perf_counter()
                self._handle_frame(msg)
            except queue.Empty:
                pass
            while True:
                try:
                    lm = self._landmark_q.get_nowait()
                except queue.Empty:
                    break
                if tic is None:
                    tic = time.perf_counter()
                self._handle_landmarks(lm)
            if tic is not None:
                self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _drain_controls(self) -> None:
        while True:
            try:
                ctrl = self._control_q.get_nowait()
                self._enabled = ctrl.rppg_enabled
                self._disabled_reason = ctrl.reason
            except queue.Empty:
                break

    def _handle_frame(self, msg: FrameMessage) -> None:
        self._frame_cache[msg.frame_index] = msg.frame
        self._frame_order.append(msg.frame_index)
        while len(self._frame_order) > self._max_cached_frames:
            old = self._frame_order.popleft()
            self._frame_cache.pop(old, None)

    def _handle_landmarks(self, msg: LandmarkMessage) -> None:
        now = msg.timestamp
        if not self._enabled:
            if now - self._last_emit_ts >= self.cfg.update_sec:
                self._last_emit_ts = now
                self.bus.publish(
                    "rppg_estimates",
                    self._stale_or_no_estimate(
                        msg.frame_index,
                        now,
                        f"paused_by_policy:{self._disabled_reason}",
                    ),
                )
            self.stats.record_skip(self.name)
            return

        frame = self._frame_cache.get(msg.frame_index)
        # Landmarks arrive in frame order, so frames at or before this index
        # can never be requested again; release them eagerly instead of
        # waiting for the cache cap.
        while self._frame_order and self._frame_order[0] <= msg.frame_index:
            old = self._frame_order.popleft()
            self._frame_cache.pop(old, None)
        if frame is None:
            self.stats.record_skip(self.name)
            return

        valid_tracking = (
            msg.face_present
            and msg.tracking_confidence >= self.cfg.min_tracking_confidence
            and msg.landmark_jitter <= self.cfg.max_landmark_jitter
            and bool(msg.roi_polygons)
        )
        # Per-ROI traces (forehead + both cheeks), as in the benchmark eval:
        # each ROI is estimated independently and fused later in the spectral
        # domain with yaw-dependent weights.
        patch_rgb: dict[str, np.ndarray | None] = {name: None for name in ROI_NAMES}
        yaw: float | None = None
        if valid_tracking:
            for name in ROI_NAMES:
                patch_rgb[name] = self._mask_mean_rgb(frame, msg.roi_polygons.get(name))
            y = msg.approx_yaw_deg
            if y is not None and math.isfinite(float(y)):
                yaw = float(y)
        valid = any(v is not None for v in patch_rgb.values())

        self._samples.append(
            _RPPGSample(timestamp=now, patch_rgb=patch_rgb, yaw_deg=yaw, valid=valid)
        )
        self._trim_samples(now)
        if now - self._last_emit_ts < self.cfg.update_sec:
            return
        self._last_emit_ts = now
        self.bus.publish("rppg_estimates", self._estimate_window(msg.frame_index, now))

    def _trim_samples(self, now: float) -> None:
        horizon = max(self.cfg.window_sec, self.cfg.startup_window_sec) + 1.0
        while self._samples and (now - self._samples[0].timestamp) > horizon:
            self._samples.popleft()

    def _estimate_window(self, frame_index: int, now: float) -> RPPGEstimateMessage:
        if not self._samples:
            return self._stale_or_no_estimate(frame_index, now, "window_too_short")
        available_sec = max(0.0, now - self._samples[0].timestamp)
        if available_sec < self.cfg.window_sec:
            use_window_sec = max(2.8, min(self.cfg.startup_window_sec, available_sec))
            min_valid_fraction = self.cfg.startup_min_valid_fraction
        else:
            use_window_sec = self.cfg.window_sec
            min_valid_fraction = self.cfg.min_valid_fraction

        w_start = now - use_window_sec
        window = [s for s in self._samples if s.timestamp >= w_start]
        min_samples = max(24, int(8.0 * use_window_sec))
        if len(window) < min_samples:
            return self._stale_or_no_estimate(frame_index, now, "window_too_short")

        valid_mask = np.array([s.valid for s in window], dtype=bool)
        valid_fraction = float(np.mean(valid_mask))
        if valid_fraction < min_valid_fraction:
            return self._stale_or_no_estimate(
                frame_index, now, "low_valid_fraction", debug={"valid_fraction": round(valid_fraction, 3)}
            )

        t = np.array([s.timestamp for s in window], dtype=np.float64)
        if t.size < 16:
            return self._stale_or_no_estimate(frame_index, now, "window_too_short")
        fs = self._estimate_fs(t)
        if fs < 8.0:
            return self._stale_or_no_estimate(
                frame_index,
                now,
                "sampling_rate_too_low",
                debug={"fs": round(fs, 2)},
            )
        dt = 1.0 / fs
        t_u = np.arange(float(t[0]), float(t[-1]) + (0.5 * dt), dt, dtype=np.float64)
        if t_u.size < 32:
            return self._stale_or_no_estimate(frame_index, now, "resample_too_short")

        # Per-ROI coverage and median yaw over the window, as in the eval.
        coverage: dict[str, float] = {}
        for name in ROI_NAMES:
            n_ok = sum(
                1
                for s in window
                if s.patch_rgb.get(name) is not None and np.all(np.isfinite(s.patch_rgb[name]))
            )
            coverage[name] = float(n_ok / len(window))
        yaws = [s.yaw_deg for s in window if s.yaw_deg is not None]
        yaw_med = float(np.median(np.array(yaws, dtype=np.float64))) if yaws else None
        patch_valid = {
            name: coverage[name] >= float(self.cfg.min_patch_coverage) for name in ROI_NAMES
        }
        valid_roi_count = int(sum(1 for ok in patch_valid.values() if ok))
        if valid_roi_count < int(max(1, self.cfg.min_valid_rois)):
            return self._stale_or_no_estimate(
                frame_index,
                now,
                "low_roi_coverage",
                debug={name: round(c, 2) for name, c in coverage.items()},
            )
        weights = self._fused_patch_weights(yaw_med, patch_valid)

        # Independent POS -> band-pass -> smoothed periodogram per ROI, then
        # yaw-weighted fusion of the power spectra (benchmark eval pipeline).
        hr_lo_hz = float(self.cfg.hr_min_bpm) / 60.0
        hr_hi_hz = float(self.cfg.hr_max_bpm) / 60.0
        patch_psd: list[np.ndarray] = []
        patch_weight: list[float] = []
        freq_axis: np.ndarray | None = None
        for name in ROI_NAMES:
            if not patch_valid[name]:
                continue
            tv_list = []
            rv_list = []
            for s in window:
                rgbv = s.patch_rgb.get(name)
                if rgbv is not None and np.all(np.isfinite(rgbv)):
                    tv_list.append(s.timestamp)
                    rv_list.append(rgbv)
            if len(tv_list) < 2:
                continue
            tv = np.array(tv_list, dtype=np.float64)
            rv = np.array(rv_list, dtype=np.float64)
            rgb_win = np.column_stack(
                [np.interp(t_u, tv, rv[:, ch]) for ch in range(3)]
            )
            bvp = self._pos_projection(
                rgb_win, fs, self.cfg.pos_segment_sec, self.cfg.pos_detrend_lambda
            )
            if bvp is None:
                continue
            bvp_bp = self._bandpass_order1(
                bvp, fs, self.cfg.pos_band_low_hz, self.cfg.pos_band_high_hz
            )
            if bvp_bp is None:
                continue
            spec = self._periodogram_smoothed(bvp_bp, fs, hr_lo_hz, hr_hi_hz)
            if spec is None:
                continue
            f_roi, p_roi = spec
            if freq_axis is None:
                freq_axis = f_roi
            elif len(freq_axis) != len(f_roi) or float(np.max(np.abs(freq_axis - f_roi))) > 1e-9:
                continue
            patch_psd.append(p_roi)
            patch_weight.append(float(weights[name]))

        if not patch_psd or freq_axis is None:
            return self._stale_or_no_estimate(frame_index, now, "pos_failed")
        pw = np.array(patch_weight, dtype=np.float64)
        if float(np.sum(pw)) <= 1e-12:
            return self._stale_or_no_estimate(frame_index, now, "pos_failed")
        pw = pw / float(np.sum(pw))
        fused = np.zeros_like(freq_axis, dtype=np.float64)
        for w_i, p_i in zip(pw, patch_psd):
            fused += float(w_i) * np.asarray(p_i, dtype=np.float64)

        # Temporal continuity state; drop it after a long quiet gap so a new
        # sitting does not inherit a stale prior.
        if (
            self._last_track_ts is not None
            and (float(now) - float(self._last_track_ts)) > float(self.cfg.stale_hold_sec)
        ):
            self._prev_peak_hr = None
            self._hr_smooth = None
        self._last_track_ts = float(now)

        # Peak selection with continuity prior and harmonic disambiguation,
        # then sub-bin parabolic refinement (benchmark eval logic).
        bpm_axis = freq_axis * 60.0
        score = fused.copy()
        prev_peak = self._prev_peak_hr
        if prev_peak is not None and math.isfinite(float(prev_peak)):
            sigma_bpm = 6.0
            prior = np.exp(-0.5 * np.square((bpm_axis - float(prev_peak)) / sigma_bpm))
            prior_half = np.exp(
                -0.5 * np.square((bpm_axis - (0.5 * float(prev_peak))) / sigma_bpm)
            )
            prior_double = np.exp(
                -0.5 * np.square((bpm_axis - (2.0 * float(prev_peak))) / (sigma_bpm * 1.2))
            )
            score *= 1.0 + (0.55 * prior) + (0.18 * prior_half) + (0.18 * prior_double)

        peak_idx = int(np.argmax(score))
        peak_hz = float(freq_axis[peak_idx])
        if prev_peak is not None:
            candidates = [peak_hz]
            half_hz = 0.5 * peak_hz
            if half_hz >= hr_lo_hz:
                candidates.append(half_hz)
            double_hz = 2.0 * peak_hz
            if double_hz <= hr_hi_hz:
                candidates.append(double_hz)
            best_hz = peak_hz
            best_score = float(np.interp(peak_hz, freq_axis, fused))
            for cand_hz in candidates:
                cand_power = float(np.interp(cand_hz, freq_axis, fused))
                cont_pen = abs((cand_hz * 60.0) - float(prev_peak))
                cand_score = cand_power - (0.015 * cont_pen)
                if cand_score > best_score:
                    best_hz = cand_hz
                    best_score = cand_score
            peak_hz = float(best_hz)

        peak_idx = int(np.argmin(np.abs(freq_axis - peak_hz)))
        peak_hz = self._parabolic_peak_freq(freq_axis, fused, peak_idx)
        hr_raw = float(np.clip(peak_hz * 60.0, self.cfg.hr_min_bpm, self.cfg.hr_max_bpm))
        if prev_peak is not None:
            delta = float(np.clip(hr_raw - float(prev_peak), -12.0, 12.0))
            hr_raw = float(prev_peak) + delta

        q = self._quality_db(freq_axis, fused, peak_hz, hr_hi_hz)
        alpha = 0.35 if q >= float(self.cfg.min_quality_db) else 0.12
        hr_out = (
            hr_raw
            if self._hr_smooth is None
            else float((alpha * hr_raw) + ((1.0 - alpha) * float(self._hr_smooth)))
        )
        self._prev_peak_hr = float(hr_raw)
        self._hr_smooth = float(hr_out)

        dbg = {
            "fs": round(fs, 2),
            "valid_fraction": round(valid_fraction, 3),
            "window_sec": round(use_window_sec, 2),
            "hr_raw_bpm": round(hr_raw, 2),
            "valid_rois": valid_roi_count,
            "min_roi_coverage": round(float(min(coverage.values())), 3),
        }
        if yaw_med is not None:
            dbg["median_yaw_deg"] = round(yaw_med, 1)

        if q < self.cfg.min_quality_db:
            if self.cfg.hard_quality_gate:
                return self._stale_or_no_estimate(frame_index, now, "low_quality", quality_db=q)
            # Soft gate: keep last reliable HR instead of publishing a noisy spike.
            dbg["candidate_hr_bpm"] = round(hr_raw, 2)
            dbg["candidate_quality_db"] = round(float(q), 2)
            return self._stale_or_no_estimate(
                frame_index,
                now,
                "low_quality_soft",
                quality_db=q,
                debug=dbg,
            )

        self._last_hr_bpm = float(hr_out)
        self._last_hr_ts = float(now)
        self._last_hr_q_db = float(q)

        return RPPGEstimateMessage(
            frame_index=frame_index,
            timestamp=now,
            state="ok",
            heart_rate_bpm=float(hr_out),
            quality_db=float(q),
            reason="",
            debug=dbg,
        )

    def _stale_or_no_estimate(
        self,
        frame_index: int,
        ts: float,
        reason: str,
        quality_db: float = 0.0,
        debug: dict[str, Any] | None = None,
    ) -> RPPGEstimateMessage:
        dbg = dict(debug or {})
        if (
            self.cfg.allow_stale_output
            and self._last_hr_bpm is not None
            and self._last_hr_ts is not None
            and (float(ts) - float(self._last_hr_ts)) <= float(self.cfg.stale_hold_sec)
        ):
            dbg["stale_age_sec"] = round(float(ts) - float(self._last_hr_ts), 2)
            return RPPGEstimateMessage(
                frame_index=frame_index,
                timestamp=ts,
                state="ok",
                heart_rate_bpm=float(self._last_hr_bpm),
                quality_db=float(self._last_hr_q_db),
                reason=f"stale:{reason}",
                debug=dbg,
            )
        return self._no_estimate(
            frame_index=frame_index,
            ts=ts,
            reason=reason,
            quality_db=quality_db,
            debug=dbg,
        )

    def _no_estimate(
        self,
        frame_index: int,
        ts: float,
        reason: str,
        quality_db: float = 0.0,
        debug: dict[str, Any] | None = None,
    ) -> RPPGEstimateMessage:
        return RPPGEstimateMessage(
            frame_index=frame_index,
            timestamp=ts,
            state="no_estimate",
            heart_rate_bpm=None,
            quality_db=float(quality_db),
            reason=reason,
            debug=debug or {},
        )

    @staticmethod
    def _mask_mean_rgb(frame_bgr: np.ndarray, poly: np.ndarray | None) -> np.ndarray | None:
        """Mean RGB inside one ROI polygon (same semantics as the benchmark
        eval helper). Masks only the polygon's bounding box: the filled pixel
        set — and therefore cv2.mean — is identical to a full-frame mask,
        without allocating and scanning the whole frame per ROI per frame."""
        if poly is None or len(poly) < 3:
            return None
        h, w = frame_bgr.shape[:2]
        p = poly.astype(np.int32)
        x0 = max(0, int(p[:, 0].min()))
        x1 = min(w, int(p[:, 0].max()) + 1)
        y0 = max(0, int(p[:, 1].min()))
        y1 = min(h, int(p[:, 1].max()) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(mask, p - np.array([[x0, y0]], dtype=np.int32), 255)
        if int(np.count_nonzero(mask)) < 50:
            return None
        b, g, r = cv2.mean(frame_bgr[y0:y1, x0:x1], mask=mask)[:3]
        return np.array([r, g, b], dtype=np.float64)

    @staticmethod
    def _estimate_fs(times: np.ndarray) -> float:
        dt = np.diff(times)
        dt = dt[dt > 1e-6]
        if len(dt) == 0:
            return 0.0
        return float(1.0 / np.median(dt))

    @staticmethod
    def _detrend_smoothness(signal: np.ndarray, lambda_value: float) -> np.ndarray | None:
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        n = x.shape[0]
        if n < 6:
            return None
        lam = float(max(1e-3, lambda_value))
        try:
            trend = spsolve(_detrend_operator(n, lam), x)
        except Exception:
            return None
        y = x - np.asarray(trend, dtype=np.float64)
        if not np.any(np.isfinite(y)):
            return None
        return y

    @staticmethod
    def _pos_projection(
        rgb: np.ndarray,
        fs: float,
        segment_sec: float,
        detrend_lambda: float = 100.0,
    ) -> np.ndarray | None:
        """POS with per-segment pulse normalization + smoothness-priors
        detrend, matching the benchmark eval implementation."""
        if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.shape[0] < 8:
            return None
        n = int(rgb.shape[0])
        l = max(4, int(round(segment_sec * fs)))
        if n < l + 1:
            return None
        h = np.zeros(n, dtype=np.float64)
        p = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], dtype=np.float64)
        for end_idx in range(l, n + 1):
            start_idx = end_idx - l
            c = rgb[start_idx:end_idx, :]
            mean_c = np.mean(c, axis=0)
            if np.any(np.abs(mean_c) < 1e-8):
                continue
            c_n = c / mean_c
            s = (c_n @ p.T).T
            s1 = s[0]
            s2 = s[1]
            std_2 = float(np.std(s2))
            if std_2 < 1e-8:
                continue
            alpha = float(np.std(s1)) / std_2
            pulse = s1 + alpha * s2
            pulse = pulse - float(np.mean(pulse))
            pulse_std = float(np.std(pulse))
            if pulse_std < 1e-8:
                continue
            h[start_idx:end_idx] += pulse / pulse_std
        if float(np.max(np.abs(h))) < 1e-10:
            return None
        return RPPGPOSModule._detrend_smoothness(h, detrend_lambda)

    @staticmethod
    def _bandpass_order1(
        signal: np.ndarray, fs: float, low_hz: float, high_hz: float
    ) -> np.ndarray | None:
        """Order-1 band-pass + unit-variance normalization (benchmark eval)."""
        nyq = 0.5 * fs
        low = max(0.01, low_hz / nyq)
        high = min(0.99, high_hz / nyq)
        if low >= high:
            return None
        b, a = _butter_band_coeffs(low, high, 1)
        try:
            out = filtfilt(b, a, np.asarray(signal, dtype=np.float64))
        except ValueError:
            return None
        out = out - float(np.mean(out))
        sd = float(np.std(out))
        if sd < 1e-10:
            return None
        return out / sd

    @staticmethod
    def _periodogram_smoothed(
        signal: np.ndarray, fs: float, f_lo: float, f_hi: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Zero-padded periodogram restricted to the HR band, lightly smoothed
        with a 5-tap kernel (benchmark eval)."""
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        if x.size < 32 or float(np.std(x)) < 1e-10:
            return None
        nfft = max(2048, 8 * (1 << int(math.ceil(math.log2(max(2, x.size))))))
        freqs, power = periodogram(
            x,
            fs=fs,
            nfft=nfft,
            detrend=False,
            window="hann",
            scaling="spectrum",
        )
        band = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(band):
            return None
        fb = freqs[band]
        pb = power[band]
        if pb.size == 0:
            return None
        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
        kernel = kernel / float(np.sum(kernel))
        smooth = np.convolve(pb, kernel, mode="same")
        return fb, smooth

    @staticmethod
    def _quality_db(freqs: np.ndarray, power: np.ndarray, peak_hz: float, f_hi: float) -> float:
        """Signal-to-noise around the peak (+2nd harmonic), in dB (eval)."""
        if power.size == 0:
            return -120.0
        signal_mask = np.abs(freqs - float(peak_hz)) <= 0.10
        harm_hz = 2.0 * float(peak_hz)
        if harm_hz <= f_hi:
            signal_mask |= np.abs(freqs - harm_hz) <= 0.10
        signal_power = float(np.sum(power[signal_mask]))
        noise_power = float(np.sum(power[~signal_mask])) + 1e-12
        if signal_power <= 0.0:
            return -120.0
        return float(10.0 * np.log10(signal_power / noise_power))

    @staticmethod
    def _fused_patch_weights(
        yaw_deg: float | None, patch_valid: dict[str, bool]
    ) -> dict[str, float]:
        """Yaw-dependent ROI weights: a turned head weights the visible cheek
        up and the forehead slightly down (benchmark eval)."""
        yaw = 0.0 if yaw_deg is None or not math.isfinite(float(yaw_deg)) else float(yaw_deg)
        yaw_n = float(np.clip(yaw / 35.0, -1.0, 1.0))
        weights = {
            "forehead": max(0.55, 1.0 - (0.15 * abs(yaw_n))),
            "left_cheek": 1.0 + max(0.0, -0.45 * yaw_n),
            "right_cheek": 1.0 + max(0.0, 0.45 * yaw_n),
        }
        for name, ok in patch_valid.items():
            if not ok:
                weights[name] = 0.0
        total = float(sum(weights.values()))
        if total <= 1e-9:
            return {name: 0.0 for name in ROI_NAMES}
        return {name: float(weights[name] / total) for name in ROI_NAMES}

    @staticmethod
    def _parabolic_peak_freq(freqs: np.ndarray, power: np.ndarray, idx: int) -> float:
        """Sub-bin peak refinement (same formulation as the benchmark eval)."""
        if idx <= 0 or idx >= len(freqs) - 1:
            return float(freqs[idx])
        y0 = float(power[idx - 1])
        y1 = float(power[idx])
        y2 = float(power[idx + 1])
        denom = y0 - (2.0 * y1) + y2
        if abs(denom) < 1e-12:
            return float(freqs[idx])
        delta = 0.5 * (y0 - y2) / denom
        delta = float(np.clip(delta, -1.0, 1.0))
        left_df = float(freqs[idx] - freqs[idx - 1])
        right_df = float(freqs[idx + 1] - freqs[idx])
        df = max(1e-9, 0.5 * (left_df + right_df))
        return float(freqs[idx] + (delta * df))


class RPPGDummyModule(StoppableWorker):
    """
    Fallback/demo plugin for runtime replacement tests.
    Emits a stable synthetic HR when policy allows, else no_estimate.
    """

    def __init__(self, bus: MessageBus, cfg: RPPGConfig, stats: RuntimeStats):
        super().__init__(name="rppg_dummy_module", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._landmark_q = self.bus.subscribe("landmarks", maxsize=8)
        self._control_q = self.bus.subscribe("module_control", maxsize=8)
        self._enabled = True
        self._reason = "ok"
        self._last_emit_ts = 0.0

    def _run(self) -> None:
        while not self._stop_event.is_set():
            tic = time.perf_counter()
            self._drain_controls()
            self.stats.set_backlog(
                self.name,
                self._landmark_q.qsize() + self._control_q.qsize(),
            )
            try:
                lm: LandmarkMessage = self._landmark_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if lm.timestamp - self._last_emit_ts < self.cfg.update_sec:
                continue
            self._last_emit_ts = lm.timestamp
            if not self._enabled:
                self.bus.publish(
                    "rppg_estimates",
                    RPPGEstimateMessage(
                        frame_index=lm.frame_index,
                        timestamp=lm.timestamp,
                        state="no_estimate",
                        heart_rate_bpm=None,
                        quality_db=0.0,
                        reason=f"paused_by_policy:{self._reason}",
                    ),
                )
                self.stats.record_skip(self.name)
            else:
                self.bus.publish(
                    "rppg_estimates",
                    RPPGEstimateMessage(
                        frame_index=lm.frame_index,
                        timestamp=lm.timestamp,
                        state="ok",
                        heart_rate_bpm=72.0,
                        quality_db=max(3.0, self.cfg.min_quality_db + 1.0),
                        reason="",
                        debug={"plugin": "dummy"},
                    ),
                )
            self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _drain_controls(self) -> None:
        while True:
            try:
                ctrl = self._control_q.get_nowait()
                self._enabled = ctrl.rppg_enabled
                self._reason = ctrl.reason
            except queue.Empty:
                break


