from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

if __package__ is None or __package__ == "":
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

import cv2
import mediapipe as mp
import numpy as np
from scipy import sparse
from scipy.signal import butter, filtfilt, periodogram
from scipy.sparse.linalg import spsolve

from webcam_sensing.config import FeatureConfig
from webcam_sensing.features.service import FeatureExtractor
from webcam_sensing.messages import FrameMessage, LandmarkMessage
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.transport.bus import StreamBus


ROI_NAMES = ("forehead", "left_cheek", "right_cheek")


@dataclass(slots=True)
class FramePatchSample:
    timestamp: float
    yaw_deg: float | None
    patch_rgb: dict[str, np.ndarray | None]


@dataclass(slots=True)
class WindowEstimate:
    timestamp: float
    hr_raw_bpm: float
    hr_bpm: float
    quality_db: float
    valid_roi_count: int
    min_roi_coverage: float
    median_yaw_deg: float | None


@dataclass(slots=True)
class SubjectEval:
    subject: str
    frames: int
    fps: float
    total_windows: int
    windows_with_estimate: int
    aligned_gt_pairs: int
    alignment_ratio: float | None
    coverage: float | None
    mae_bpm: float | None
    rmse_bpm: float | None
    mape_pct: float | None
    pearson_r: float | None
    notes: list[str]


def _drain_queue(q) -> list[object]:
    out: list[object] = []
    while True:
        try:
            out.append(q.get_nowait())
        except Exception:
            break
    return out


def _parse_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 3:
        raise ValueError(f"Unexpected ground_truth.txt format in {path}")
    gt_hr = np.array([float(x) for x in lines[1].split()], dtype=np.float64)
    gt_ts = np.array([float(x) for x in lines[2].split()], dtype=np.float64)
    if len(gt_hr) != len(gt_ts):
        raise ValueError(f"Ground-truth HR/timestamp length mismatch in {path}")
    keep = np.isfinite(gt_hr) & np.isfinite(gt_ts) & (gt_hr >= 40.0) & (gt_hr <= 180.0)
    return gt_hr[keep], gt_ts[keep]


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _mask_mean_rgb(frame_bgr: np.ndarray, poly: np.ndarray | None) -> np.ndarray | None:
    if poly is None or len(poly) < 3:
        return None
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly.astype(np.int32), 255)
    if int(np.count_nonzero(mask)) < 50:
        return None
    b, g, r = cv2.mean(frame_bgr, mask=mask)[:3]
    return np.array([r, g, b], dtype=np.float64)


def _estimate_fs(times: np.ndarray) -> float:
    dt = np.diff(times)
    dt = dt[dt > 1e-6]
    if len(dt) == 0:
        return 0.0
    return float(1.0 / np.median(dt))


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << int(math.ceil(math.log2(n)))


def _parabolic_peak_freq(freqs: np.ndarray, power: np.ndarray, idx: int) -> float:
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


def _detrend_smoothness(signal: np.ndarray, lambda_value: float) -> np.ndarray | None:
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    n = x.shape[0]
    if n < 6:
        return None
    lam = float(max(1e-3, lambda_value))
    i_mat = sparse.eye(n, format="csc")
    d_mat = sparse.diags(
        diagonals=[np.ones(n), -2.0 * np.ones(n), np.ones(n)],
        offsets=[0, 1, 2],
        shape=(n - 2, n),
        format="csc",
    )
    try:
        trend = spsolve(i_mat + (lam * lam) * (d_mat.T @ d_mat), x)
    except Exception:
        return None
    y = x - np.asarray(trend, dtype=np.float64)
    if not np.any(np.isfinite(y)):
        return None
    return y


def _pos_projection(rgb: np.ndarray, fs: float, segment_sec: float, detrend_lambda: float) -> np.ndarray | None:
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
    return _detrend_smoothness(h, detrend_lambda)


def _bandpass_order1(signal: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray | None:
    nyq = 0.5 * fs
    low = max(0.01, low_hz / nyq)
    high = min(0.99, high_hz / nyq)
    if low >= high:
        return None
    b, a = butter(1, [low, high], btype="band")
    try:
        out = filtfilt(b, a, np.asarray(signal, dtype=np.float64))
    except ValueError:
        return None
    out = out - float(np.mean(out))
    sd = float(np.std(out))
    if sd < 1e-10:
        return None
    return out / sd


def _periodogram_smoothed(signal: np.ndarray, fs: float, f_lo: float, f_hi: float) -> tuple[np.ndarray, np.ndarray] | None:
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < 32 or float(np.std(x)) < 1e-10:
        return None
    nfft = max(2048, 8 * _next_pow2(x.size))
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


def _quality_db(freqs: np.ndarray, power: np.ndarray, peak_hz: float, f_hi: float) -> float:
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


def _fused_patch_weights(yaw_deg: float | None, patch_valid: dict[str, bool]) -> dict[str, float]:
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


def _extract_samples(subject_dir: Path, feature_cfg: FeatureConfig) -> tuple[list[FramePatchSample], int, float]:
    video_path = subject_dir / "vid.avi"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 1.0:
        fps = 30.0

    bus = StreamBus()
    stats = RuntimeStats()
    feature = FeatureExtractor(bus=bus, cfg=feature_cfg, stats=stats)
    landmarks_q = bus.subscribe("landmarks", maxsize=8)

    out: list[FramePatchSample] = []
    frame_index = 0
    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=feature_cfg.min_detection_confidence,
        min_tracking_confidence=feature_cfg.min_tracking_confidence,
    ) as face_mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if math.isfinite(ts_msec) and ts_msec > 0.0:
                ts = ts_msec / 1000.0
            else:
                ts = float(frame_index / max(fps, 1e-6))
            msg = FrameMessage(frame_index=frame_index, timestamp=ts, frame=frame)
            feature._handle_frame(face_mesh, msg)

            lm_msg: LandmarkMessage | None = None
            for item in _drain_queue(landmarks_q):
                if isinstance(item, LandmarkMessage):
                    lm_msg = item
            patch_rgb = {name: None for name in ROI_NAMES}
            yaw = None
            if lm_msg is not None and lm_msg.face_present and lm_msg.roi_polygons:
                yaw = lm_msg.approx_yaw_deg
                for name in ROI_NAMES:
                    patch_rgb[name] = _mask_mean_rgb(frame, lm_msg.roi_polygons.get(name))
            out.append(FramePatchSample(timestamp=ts, yaw_deg=yaw, patch_rgb=patch_rgb))
            frame_index += 1

    cap.release()
    return out, frame_index, float(fps)


def _build_uniform_patch_trace(samples: list[FramePatchSample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.array([s.timestamp for s in samples], dtype=np.float64)
    if times.size < 16:
        raise RuntimeError("Too few frame timestamps for evaluation")
    fs = _estimate_fs(times)
    if fs <= 1.0:
        raise RuntimeError("Failed to estimate sampling rate from video timestamps")
    dt = 1.0 / fs
    t_u = np.arange(float(times[0]), float(times[-1]) + (0.5 * dt), dt, dtype=np.float64)
    rgb_u = np.zeros((t_u.size, len(ROI_NAMES), 3), dtype=np.float64)
    valid_u = np.zeros((t_u.size, len(ROI_NAMES)), dtype=bool)

    for roi_idx, name in enumerate(ROI_NAMES):
        raw = np.full((times.size, 3), np.nan, dtype=np.float64)
        valid = np.zeros((times.size,), dtype=bool)
        for i, sample in enumerate(samples):
            rgb = sample.patch_rgb.get(name)
            if rgb is not None and np.all(np.isfinite(rgb)):
                raw[i, :] = rgb
                valid[i] = True
        if int(np.count_nonzero(valid)) < 2:
            continue
        tv = times[valid]
        valid_u[:, roi_idx] = True
        for ch in range(3):
            raw_ch = raw[valid, ch]
            rgb_u[:, roi_idx, ch] = np.interp(t_u, tv, raw_ch)
    return t_u, rgb_u, valid_u


def _window_patch_validity(samples: list[FramePatchSample], win_start: float, win_end: float) -> tuple[dict[str, float], float | None]:
    in_window = [s for s in samples if win_start <= s.timestamp <= win_end]
    if not in_window:
        return {name: 0.0 for name in ROI_NAMES}, None
    coverage: dict[str, float] = {}
    yaws: list[float] = []
    for name in ROI_NAMES:
        valid_count = sum(
            1
            for s in in_window
            if s.patch_rgb.get(name) is not None and np.all(np.isfinite(s.patch_rgb[name]))
        )
        coverage[name] = float(valid_count / len(in_window))
    for sample in in_window:
        if sample.yaw_deg is not None and math.isfinite(float(sample.yaw_deg)):
            yaws.append(float(sample.yaw_deg))
    yaw = float(np.median(np.array(yaws, dtype=np.float64))) if yaws else None
    return coverage, yaw


def _estimate_windows(
    samples: list[FramePatchSample],
    t_u: np.ndarray,
    rgb_u: np.ndarray,
    valid_u: np.ndarray,
    strict_gating: bool,
    *,
    quality_threshold_db: float,
    min_patch_coverage: float,
    min_valid_rois: int,
    startup_discard_sec: float,
    pred_time_shift_sec: float,
    use_raw_hr: bool,
) -> tuple[list[float], list[float], int, list[WindowEstimate]]:
    fs = _estimate_fs(t_u)
    window_sec = 6.0
    hop_sec = 1.0
    seg_sec = 1.6
    band_lo = 0.75
    band_hi = 3.0
    hr_lo_hz = 40.0 / 60.0
    hr_hi_hz = 180.0 / 60.0

    first_end = float(t_u[0] + window_sec + max(0.0, startup_discard_sec))
    last_end = float(t_u[-1])
    end_times = np.arange(first_end, last_end + 1e-9, hop_sec, dtype=np.float64)

    pred_ts: list[float] = []
    pred_hr: list[float] = []
    records: list[WindowEstimate] = []
    prev_peak_hr: float | None = None
    prev_output_hr: float | None = None

    for win_end in end_times:
        win_start = float(win_end - window_sec)
        idx = (t_u >= win_start) & (t_u <= win_end + 1e-9)
        if int(np.count_nonzero(idx)) < 32:
            continue

        coverage, yaw_deg = _window_patch_validity(samples, win_start, win_end)
        patch_valid = {name: coverage[name] >= float(min_patch_coverage) for name in ROI_NAMES}
        valid_roi_count = int(sum(1 for ok in patch_valid.values() if ok))
        if valid_roi_count < int(max(1, min_valid_rois)):
            continue
        weights = _fused_patch_weights(yaw_deg, patch_valid)

        patch_psd: list[np.ndarray] = []
        patch_weight: list[float] = []
        freq_axis: np.ndarray | None = None
        for roi_idx, name in enumerate(ROI_NAMES):
            if not patch_valid[name] or not bool(np.any(valid_u[idx, roi_idx])):
                continue
            rgb_win = rgb_u[idx, roi_idx, :]
            bvp = _pos_projection(rgb_win, fs, seg_sec, 100.0)
            if bvp is None:
                continue
            bvp_bp = _bandpass_order1(bvp, fs, band_lo, band_hi)
            if bvp_bp is None:
                continue
            spec = _periodogram_smoothed(bvp_bp, fs, hr_lo_hz, hr_hi_hz)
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
            continue

        pw = np.array(patch_weight, dtype=np.float64)
        if float(np.sum(pw)) <= 1e-12:
            continue
        pw = pw / float(np.sum(pw))
        fused = np.zeros_like(freq_axis, dtype=np.float64)
        for w_i, p_i in zip(pw, patch_psd):
            fused += float(w_i) * np.asarray(p_i, dtype=np.float64)

        bpm_axis = freq_axis * 60.0
        score = fused.copy()
        if prev_peak_hr is not None and math.isfinite(float(prev_peak_hr)):
            sigma_bpm = 6.0
            prior = np.exp(-0.5 * np.square((bpm_axis - float(prev_peak_hr)) / sigma_bpm))
            prior_half = np.exp(-0.5 * np.square((bpm_axis - (0.5 * float(prev_peak_hr))) / sigma_bpm))
            prior_double = np.exp(-0.5 * np.square((bpm_axis - (2.0 * float(prev_peak_hr))) / (sigma_bpm * 1.2)))
            score *= 1.0 + (0.55 * prior) + (0.18 * prior_half) + (0.18 * prior_double)

        peak_idx = int(np.argmax(score))
        peak_hz = float(freq_axis[peak_idx])

        if prev_peak_hr is not None:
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
                cont_pen = abs((cand_hz * 60.0) - float(prev_peak_hr))
                cand_score = cand_power - (0.015 * cont_pen)
                if cand_score > best_score:
                    best_hz = cand_hz
                    best_score = cand_score
            peak_hz = float(best_hz)

        peak_idx = int(np.argmin(np.abs(freq_axis - peak_hz)))
        peak_hz = _parabolic_peak_freq(freq_axis, fused, peak_idx)
        hr_raw = float(np.clip(peak_hz * 60.0, 40.0, 180.0))

        if prev_peak_hr is not None:
            delta = float(np.clip(hr_raw - float(prev_peak_hr), -12.0, 12.0))
            hr_raw = float(prev_peak_hr + delta)

        q_db = _quality_db(freq_axis, fused, peak_hz, hr_hi_hz)
        alpha = 0.35 if q_db >= float(quality_threshold_db) else 0.12
        hr_out = hr_raw if prev_output_hr is None else float((alpha * hr_raw) + ((1.0 - alpha) * float(prev_output_hr)))

        prev_peak_hr = hr_raw
        records.append(
            WindowEstimate(
                timestamp=float(win_end + pred_time_shift_sec),
                hr_raw_bpm=float(hr_raw),
                hr_bpm=float(hr_out),
                quality_db=float(q_db),
                valid_roi_count=valid_roi_count,
                min_roi_coverage=float(min(coverage.values()) if coverage else 0.0),
                median_yaw_deg=yaw_deg,
            )
        )
        if strict_gating and q_db < float(quality_threshold_db):
            continue
        prev_output_hr = hr_out
        pred_ts.append(float(win_end + pred_time_shift_sec))
        pred_hr.append(float(hr_raw if use_raw_hr else hr_out))

    return pred_ts, pred_hr, int(end_times.size), records


def _subject_metrics(
    subject: str,
    fps: float,
    frames: int,
    pred_ts: list[float],
    pred_hr: list[float],
    total_windows: int,
    gt_hr: np.ndarray,
    gt_ts: np.ndarray,
    nearest_gt_max_gap_sec: float,
) -> SubjectEval:
    notes: list[str] = []
    windows_with_estimate = len(pred_hr)
    coverage = float(windows_with_estimate / total_windows) if total_windows > 0 else None
    if windows_with_estimate == 0:
        notes.append("no_estimates")
        return SubjectEval(
            subject=subject,
            frames=frames,
            fps=fps,
            total_windows=total_windows,
            windows_with_estimate=0,
            aligned_gt_pairs=0,
            alignment_ratio=None,
            coverage=coverage,
            mae_bpm=None,
            rmse_bpm=None,
            mape_pct=None,
            pearson_r=None,
            notes=notes,
        )

    pred_ts_arr = np.array(pred_ts, dtype=np.float64)
    pred_hr_arr = np.array(pred_hr, dtype=np.float64)
    in_range = (pred_ts_arr >= gt_ts[0]) & (pred_ts_arr <= gt_ts[-1])
    pred_ts_arr = pred_ts_arr[in_range]
    pred_hr_arr = pred_hr_arr[in_range]
    if pred_ts_arr.size == 0:
        notes.append("predictions_outside_gt_time")
        return SubjectEval(
            subject=subject,
            frames=frames,
            fps=fps,
            total_windows=total_windows,
            windows_with_estimate=windows_with_estimate,
            aligned_gt_pairs=0,
            alignment_ratio=0.0,
            coverage=coverage,
            mae_bpm=None,
            rmse_bpm=None,
            mape_pct=None,
            pearson_r=None,
            notes=notes,
        )

    nearest_gap = np.full(pred_ts_arr.shape, np.inf, dtype=np.float64)
    for i, ts in enumerate(pred_ts_arr):
        j = int(np.searchsorted(gt_ts, ts))
        if j < len(gt_ts):
            nearest_gap[i] = min(nearest_gap[i], abs(float(gt_ts[j]) - float(ts)))
        if j > 0:
            nearest_gap[i] = min(nearest_gap[i], abs(float(gt_ts[j - 1]) - float(ts)))
    aligned = nearest_gap <= float(max(0.0, nearest_gt_max_gap_sec))
    pred_ts_arr = pred_ts_arr[aligned]
    pred_hr_arr = pred_hr_arr[aligned]
    aligned_pairs = int(pred_hr_arr.size)
    alignment_ratio = float(aligned_pairs / max(1, windows_with_estimate))
    if aligned_pairs == 0:
        notes.append("no_aligned_pairs")
        return SubjectEval(
            subject=subject,
            frames=frames,
            fps=fps,
            total_windows=total_windows,
            windows_with_estimate=windows_with_estimate,
            aligned_gt_pairs=0,
            alignment_ratio=alignment_ratio,
            coverage=coverage,
            mae_bpm=None,
            rmse_bpm=None,
            mape_pct=None,
            pearson_r=None,
            notes=notes,
        )

    gt_interp = np.interp(pred_ts_arr, gt_ts, gt_hr)
    err = pred_hr_arr - gt_interp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(np.square(err))))
    denom = np.clip(np.abs(gt_interp), 1e-6, None)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    pearson = _safe_pearson(pred_hr_arr, gt_interp)
    if pearson is None:
        notes.append("pearson_undefined")

    return SubjectEval(
        subject=subject,
        frames=frames,
        fps=fps,
        total_windows=total_windows,
        windows_with_estimate=windows_with_estimate,
        aligned_gt_pairs=aligned_pairs,
        alignment_ratio=alignment_ratio,
        coverage=coverage,
        mae_bpm=mae,
        rmse_bpm=rmse,
        mape_pct=mape,
        pearson_r=pearson,
        notes=notes,
    )


def _evaluate_subject(
    subject_dir: Path,
    feature_cfg: FeatureConfig,
    strict_gating: bool,
    *,
    quality_threshold_db: float,
    min_patch_coverage: float,
    min_valid_rois: int,
    startup_discard_sec: float,
    pred_time_shift_sec: float,
    nearest_gt_max_gap_sec: float,
    use_raw_hr: bool,
) -> SubjectEval:
    gt_hr, gt_ts = _parse_ground_truth(subject_dir / "ground_truth.txt")
    samples, frames, fps = _extract_samples(subject_dir, feature_cfg=feature_cfg)
    t_u, rgb_u, valid_u = _build_uniform_patch_trace(samples)
    pred_ts, pred_hr, total_windows, _records = _estimate_windows(
        samples=samples,
        t_u=t_u,
        rgb_u=rgb_u,
        valid_u=valid_u,
        strict_gating=strict_gating,
        quality_threshold_db=float(quality_threshold_db),
        min_patch_coverage=float(min_patch_coverage),
        min_valid_rois=int(min_valid_rois),
        startup_discard_sec=float(startup_discard_sec),
        pred_time_shift_sec=float(pred_time_shift_sec),
        use_raw_hr=bool(use_raw_hr),
    )
    return _subject_metrics(
        subject=subject_dir.name,
        fps=fps,
        frames=frames,
        pred_ts=pred_ts,
        pred_hr=pred_hr,
        total_windows=total_windows,
        gt_hr=gt_hr,
        gt_ts=gt_ts,
        nearest_gt_max_gap_sec=float(nearest_gt_max_gap_sec),
    )


def _mean(values: list[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.mean(np.array(vals, dtype=np.float64)))


def _build_summary(
    dataset_root: Path,
    config_name: str,
    protocol: dict[str, object],
    results: list[SubjectEval],
) -> dict[str, object]:
    aligned_subjects = [r for r in results if r.aligned_gt_pairs > 0]
    total_windows = int(sum(r.total_windows for r in results))
    total_estimates = int(sum(r.windows_with_estimate for r in results))
    total_aligned = int(sum(r.aligned_gt_pairs for r in results))

    mae_pair = None
    rmse_pair = None
    if total_aligned > 0:
        mae_pair = float(
            sum(float(r.mae_bpm or 0.0) * r.aligned_gt_pairs for r in aligned_subjects) / total_aligned
        )
        mse_pair = float(
            sum((float(r.rmse_bpm or 0.0) ** 2) * r.aligned_gt_pairs for r in aligned_subjects) / total_aligned
        )
        rmse_pair = float(math.sqrt(max(0.0, mse_pair)))

    weighted_r = None
    pearson_valid = [r for r in aligned_subjects if r.pearson_r is not None]
    if pearson_valid:
        weights = np.array([r.aligned_gt_pairs for r in pearson_valid], dtype=np.float64)
        vals = np.array([float(r.pearson_r) for r in pearson_valid], dtype=np.float64)
        if float(np.sum(weights)) > 0:
            weighted_r = float(np.sum(weights * vals) / np.sum(weights))

    aggregate = {
        "mae": mae_pair,
        "rmse": rmse_pair,
        "windows": total_estimates,
        "aligned": total_aligned,
        "alignment_ratio": float(total_aligned / total_estimates) if total_estimates > 0 else None,
        "coverage": _mean([r.coverage for r in results]),
        "subject_count": len(results),
        "completed_count": int(sum(1 for r in results if r.aligned_gt_pairs > 0)),
    }
    subjects = [asdict(r) for r in results]
    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    summary = {
        "dataset_root": str(dataset_root.resolve()),
        "config": config_name,
        "generated_at": generated_at,
        "protocol": protocol,
        "subjects": subjects,
        "aggregate": aggregate,
        # Legacy flat keys preserved for compatibility with existing expected snapshots.
        "subject_count": len(results),
        "mean_subject_mae_bpm": _mean([r.mae_bpm for r in results]),
        "mean_subject_rmse_bpm": _mean([r.rmse_bpm for r in results]),
        "mean_subject_mape_pct": _mean([r.mape_pct for r in results]),
        "mean_pearson_r": _mean([r.pearson_r for r in results]),
        "weighted_pearson_r": weighted_r,
        "windows_with_estimate": total_estimates,
        "aligned_gt_pairs": total_aligned,
        "alignment_ratio": aggregate["alignment_ratio"],
        "macro_mean_coverage": aggregate["coverage"],
        "total_windows": total_windows,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Matched 42-video offline rPPG benchmark")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", choices=["no_gate", "strict_gate"], required=True)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--quality-threshold-db", type=float, default=-3.5)
    parser.add_argument("--min-patch-coverage", type=float, default=0.4)
    parser.add_argument("--min-valid-rois", type=int, default=2)
    parser.add_argument("--startup-discard-sec", type=float, default=0.0)
    parser.add_argument("--pred-time-shift-sec", type=float, default=-1.1)
    parser.add_argument("--nearest-gt-max-gap-sec", type=float, default=0.35)
    parser.add_argument("--use-raw-hr", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_cfg = FeatureConfig(gaze_method="mediapipe_iris")
    strict_gating = args.config == "strict_gate"
    protocol = {
        "window_sec": 6.0,
        "update_sec": 1.0,
        "pos_segment_sec": 1.6,
        "detrend_lambda": 100.0,
        "band_low_hz": 0.75,
        "band_high_hz": 3.0,
        "hr_min_bpm": 40.0,
        "hr_max_bpm": 180.0,
        "quality_threshold_db": float(args.quality_threshold_db),
        "min_patch_coverage": float(args.min_patch_coverage),
        "min_valid_rois": int(args.min_valid_rois),
        "startup_discard_sec": float(args.startup_discard_sec),
        "pred_time_shift_sec": float(args.pred_time_shift_sec),
        "nearest_gt_max_gap_sec": float(args.nearest_gt_max_gap_sec),
        "use_raw_hr": bool(args.use_raw_hr),
        "strict_gate": bool(strict_gating),
        "cache_dependent": False,
    }

    subject_dirs = sorted([p for p in dataset_root.glob("subject*") if p.is_dir()])
    if args.subjects:
        wanted = set(args.subjects)
        subject_dirs = [p for p in subject_dirs if p.name in wanted]

    results: list[SubjectEval] = []
    for idx, subject_dir in enumerate(subject_dirs, start=1):
        print(f"[{idx}/{len(subject_dirs)}] {subject_dir.name}", flush=True)
        result = _evaluate_subject(
            subject_dir=subject_dir,
            feature_cfg=feature_cfg,
            strict_gating=strict_gating,
            quality_threshold_db=float(args.quality_threshold_db),
            min_patch_coverage=float(args.min_patch_coverage),
            min_valid_rois=int(args.min_valid_rois),
            startup_discard_sec=float(args.startup_discard_sec),
            pred_time_shift_sec=float(args.pred_time_shift_sec),
            nearest_gt_max_gap_sec=float(args.nearest_gt_max_gap_sec),
            use_raw_hr=bool(args.use_raw_hr),
        )
        results.append(result)

    summary = _build_summary(dataset_root, str(args.config), protocol, results)
    out_path = output_dir / "rplay_pos_eval_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote={out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
