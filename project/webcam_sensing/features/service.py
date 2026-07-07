from __future__ import annotations

import math
import os
import queue
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from webcam_sensing.config import FeatureConfig
from webcam_sensing.messages import FrameMessage, LandmarkMessage, LandmarkQualityMessage
from webcam_sensing.runtime.state import RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.protocols import MessageBus

class _LandmarkState:
    points_norm: np.ndarray | None = None


@dataclass(slots=True)
class _EyeTrackState:
    center_xy: np.ndarray | None = None
    radius_px: float = 0.0
    calib_center_xy: np.ndarray | None = None
    calib_count: int = 0
    disp_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))


class InceKimGazeTracker:
    """
    Classical gaze tracker inspired by Ince & Kim (2011):
    - Haar-like face/eye socket detection,
    - DAISMI-like stable pseudo-pupil center (deformable intensity+shape),
    - DTBGE-like directional energy mapping to displacement.
    """

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg
        self._method = str(cfg.gaze_method).strip().lower()
        self._left = _EyeTrackState()
        self._right = _EyeTrackState()
        self._last_face_rect: tuple[int, int, int, int] | None = None
        self._last_eye_rects: list[tuple[int, int, int, int]] | None = None
        self._last_result: dict[str, Any] = {}
        self._frame_counter = 0
        self._detect_counter = 0
        self._force_detect = False
        # Sample-direction tables for the DAISMI ring and DTBGE probes; built
        # with math.cos/sin so the values match scalar evaluation exactly.
        angles24 = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        self._sv_cos = np.array([math.cos(float(t)) for t in angles24], dtype=np.float64)
        self._sv_sin = np.array([math.sin(float(t)) for t in angles24], dtype=np.float64)
        angles16 = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        self._db_cos = np.array([math.cos(float(t)) for t in angles16], dtype=np.float64)
        self._db_sin = np.array([math.sin(float(t)) for t in angles16], dtype=np.float64)

        if self._method != "ince_kim_2011":
            self._enabled = False
            self._face_cascade = None
            self._eye_cascade = None
            return

        self._face_cascade = self._load_cascade("haarcascade_frontalface_default.xml")
        self._eye_cascade = self._load_cascade("haarcascade_eye_tree_eyeglasses.xml")
        if self._eye_cascade is None:
            self._eye_cascade = self._load_cascade("haarcascade_eye.xml")
        self._enabled = self._face_cascade is not None and self._eye_cascade is not None

    @staticmethod
    def _load_cascade(xml_name: str) -> cv2.CascadeClassifier | None:
        base = getattr(cv2.data, "haarcascades", "")
        path = os.path.join(base, xml_name) if base else ""
        if not path or not os.path.exists(path):
            return None
        c = cv2.CascadeClassifier(path)
        if c.empty():
            return None
        return c

    @staticmethod
    def _rect_area(rect: tuple[int, int, int, int]) -> int:
        _, _, w, h = rect
        return int(max(0, w) * max(0, h))

    def _detect_face(self, gray: np.ndarray) -> tuple[int, int, int, int] | None:
        if self._face_cascade is None:
            return None
        h, w = gray.shape[:2]
        min_w = max(80, int(0.16 * w))
        min_h = max(80, int(0.16 * h))
        scale = float(np.clip(self.cfg.gaze_detect_downscale, 0.25, 1.0))
        det_img = gray
        inv = 1.0
        if scale < 0.999:
            det_img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            min_w = max(8, int(min_w * scale))
            min_h = max(8, int(min_h * scale))
            inv = 1.0 / scale
        faces = self._face_cascade.detectMultiScale(
            det_img,
            scaleFactor=float(max(1.01, self.cfg.gaze_face_scale_factor)),
            minNeighbors=int(max(2, self.cfg.gaze_face_min_neighbors)),
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=(min_w, min_h),
        )
        if len(faces) > 0:
            rects = [tuple(int(round(v * inv)) for v in r) for r in faces]
            best = max(rects, key=self._rect_area)
            self._last_face_rect = best
            return best
        return self._last_face_rect

    def _detect_eyes(self, face_gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._eye_cascade is None:
            return []
        h, w = face_gray.shape[:2]
        upper_h = max(16, int(0.62 * h))
        roi = face_gray[:upper_h, :]
        min_w = max(16, int(0.12 * w))
        min_h = max(10, int(0.08 * h))
        eyes = self._eye_cascade.detectMultiScale(
            roi,
            scaleFactor=float(max(1.01, self.cfg.gaze_eye_scale_factor)),
            minNeighbors=int(max(2, self.cfg.gaze_eye_min_neighbors)),
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=(min_w, min_h),
        )
        out: list[tuple[int, int, int, int]] = []
        for e in eyes:
            x, y, ew, eh = [int(v) for v in e]
            ar = float(ew) / max(1.0, float(eh))
            if ar < 1.0 or ar > 6.0:
                continue
            out.append((x, y, ew, eh))
        if len(out) < 2:
            return []
        out.sort(key=lambda r: (-(r[2] * r[3]), r[1]))
        out = out[:4]
        out.sort(key=lambda r: r[0])
        left = out[0]
        right = out[-1]
        if abs((left[0] + left[2] * 0.5) - (right[0] + right[2] * 0.5)) < (0.12 * w):
            return []
        return [left, right]

    @staticmethod
    def _integral_patch_mean(ii: np.ndarray, w: int, h: int, cx: float, cy: float, r: int) -> float:
        """Mean of the (2r+1)^2 patch around (cx, cy) via a summed-area table.

        `ii` is cv2.integral() of the source image; equals np.mean over the
        clamped patch exactly (integer/0-1 sums are exact in float64).
        """
        x0 = max(0, int(round(cx)) - r)
        x1 = min(w, int(round(cx)) + r + 1)
        y0 = max(0, int(round(cy)) - r)
        y1 = min(h, int(round(cy)) + r + 1)
        if x0 >= x1 or y0 >= y1:
            return float("nan")
        s = float(ii[y1, x1]) - float(ii[y0, x1]) - float(ii[y1, x0]) + float(ii[y0, x0])
        return s / float((x1 - x0) * (y1 - y0))

    def _shape_vertices(
        self, eye_gray: np.ndarray, cx: float, cy: float, r0: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Darkest-ring vertices for one candidate circle, in scalar float
        order (bit-identical to the pre-vectorization implementation)."""
        h, w = eye_gray.shape[:2]
        radii = np.linspace(0.55 * r0, 1.40 * r0, 9)
        xs = cx + radii[None, :] * self._sv_cos[:, None]
        ys = cy + radii[None, :] * self._sv_sin[:, None]
        ix = np.round(xs).astype(np.int64)
        iy = np.round(ys).astype(np.int64)
        valid = (ix >= 1) & (iy >= 1) & (ix <= (w - 2)) & (iy <= (h - 2))
        vals = np.full(ix.shape, np.inf, dtype=np.float64)
        if valid.any():
            vals[valid] = eye_gray[iy[valid], ix[valid]].astype(np.float64)
        rows = np.arange(vals.shape[0])
        best_j = np.argmin(vals, axis=1)
        best_v = vals[rows, best_j]
        ok = np.isfinite(best_v)
        if int(np.count_nonzero(ok)) < 8:
            return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
        verts = np.column_stack((xs[rows, best_j][ok], ys[rows, best_j][ok]))
        return np.ascontiguousarray(verts, dtype=np.float64), best_v[ok]

    def _shape_vertices_batch(
        self, g: np.ndarray, cxs: np.ndarray, cys: np.ndarray, rads: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Darkest-ring vertices for a batch of K candidate circles at once.

        For each candidate and each of the 24 ring angles, picks the darkest
        sample among 9 radii (first minimum, matching the scalar strict `<`
        scan). Returns (bx, by, bv, ok), each (K, 24): darkest-sample x/y
        positions, its gray value, and whether the angle had any in-bounds
        sample.
        """
        h, w = g.shape[:2]
        radii = np.linspace(0.55 * rads, 1.40 * rads, 9, axis=1)  # (K, 9)
        xs = cxs[:, None, None] + radii[:, None, :] * self._sv_cos[None, :, None]
        ys = cys[:, None, None] + radii[:, None, :] * self._sv_sin[None, :, None]
        ix = np.round(xs).astype(np.int64)
        iy = np.round(ys).astype(np.int64)
        valid = (ix >= 1) & (iy >= 1) & (ix <= (w - 2)) & (iy <= (h - 2))
        vals = np.full(ix.shape, np.inf, dtype=np.float64)
        if valid.any():
            vals[valid] = g[iy[valid], ix[valid]].astype(np.float64)
        best_j = np.argmin(vals, axis=2)[:, :, None]
        bx = np.take_along_axis(xs, best_j, axis=2)[:, :, 0]
        by = np.take_along_axis(ys, best_j, axis=2)[:, :, 0]
        bv = np.take_along_axis(vals, best_j, axis=2)[:, :, 0]
        ok = np.isfinite(bv)
        return bx, by, bv, ok

    def _daismi_center(
        self, eye_gray: np.ndarray, state: _EyeTrackState
    ) -> tuple[np.ndarray | None, float, float]:
        h, w = eye_gray.shape[:2]
        if h < 10 or w < 10:
            return None, 0.0, 0.0
        g = cv2.GaussianBlur(eye_gray, (5, 5), 0.0)
        dark_pct = float(np.clip(self.cfg.gaze_dark_percentile, 5.0, 45.0))
        dark_thr = float(np.percentile(g, dark_pct))
        dark_mask = (g <= dark_thr).astype(np.float64)
        ii_g = cv2.integral(g)
        ii_dark = cv2.integral(dark_mask)

        if state.center_xy is None or not np.all(np.isfinite(state.center_xy)):
            cx0 = 0.5 * w
            cy0 = 0.52 * h
        else:
            cx0 = float(state.center_xy[0])
            cy0 = float(state.center_xy[1])

        base_r = (
            float(state.radius_px)
            if state.radius_px > 1.0
            else float(max(2.0, self.cfg.gaze_template_radius_ratio * min(w, h)))
        )
        x_off = [-0.14 * w, 0.0, 0.14 * w]
        y_off = [-0.10 * h, 0.0, 0.10 * h]
        r_scales = [0.85, 1.0, 1.15]

        # All 27 (dx, dy, r-scale) candidates are evaluated in one tensorized
        # pass; the flattening order matches the scalar nesting so the argmin
        # over scores picks the same candidate on ties.
        cand = [
            (
                float(np.clip(cx0 + dx, 2.0, w - 3.0)),
                float(np.clip(cy0 + dy, 2.0, h - 3.0)),
                float(np.clip(base_r * rs, 2.0, 0.48 * min(w, h))),
            )
            for dx in x_off
            for dy in y_off
            for rs in r_scales
        ]
        cxs = np.array([c[0] for c in cand], dtype=np.float64)
        cys = np.array([c[1] for c in cand], dtype=np.float64)
        rads = np.array([c[2] for c in cand], dtype=np.float64)

        bx, by, bv, ok = self._shape_vertices_batch(g, cxs, cys, rads)
        counts = ok.sum(axis=1)
        safe_n = np.maximum(counts, 1).astype(np.float64)
        csx = np.where(ok, bx, 0.0).sum(axis=1) / safe_n
        csy = np.where(ok, by, 0.0).sum(axis=1) / safe_n
        dxv = np.where(ok, bx - csx[:, None], 0.0)
        dyv = np.where(ok, by - csy[:, None], 0.0)
        rrk = np.sqrt((dxv * dxv) + (dyv * dyv))
        rr_mu = rrk.sum(axis=1) / safe_n
        dev = np.where(ok, rrk - rr_mu[:, None], 0.0)
        rr_sd = np.sqrt((dev * dev).sum(axis=1) / safe_n)
        rr_cv = rr_sd / np.maximum(1e-6, rr_mu)
        ring_mean = np.where(ok, bv, 0.0).sum(axis=1) / safe_n

        # Center intensity / darkness: 5x5 patch means around each candidate
        # shape center from the summed-area tables (exact integer/0-1 sums).
        rcx = np.round(csx).astype(np.int64)
        rcy = np.round(csy).astype(np.int64)
        px0 = np.maximum(0, rcx - 2)
        px1 = np.minimum(w, rcx + 3)
        py0 = np.maximum(0, rcy - 2)
        py1 = np.minimum(h, rcy + 3)
        area = np.maximum((px1 - px0) * (py1 - py0), 1)
        center_mean = (
            ii_g[py1, px1] - ii_g[py0, px1] - ii_g[py1, px0] + ii_g[py0, px0]
        ) / area
        center_dark = (
            ii_dark[py1, px1] - ii_dark[py0, px1] - ii_dark[py1, px0] + ii_dark[py0, px0]
        ) / area

        # DAISMI-like deformable intensity/shape objective.
        score = (0.62 * center_mean) + (0.38 * ring_mean) + (40.0 * rr_cv) - (
            18.0 * center_dark
        )
        usable = (
            (counts >= 8)
            & ((px1 > px0) & (py1 > py0))
            & np.isfinite(center_mean)
            & np.isfinite(center_dark)
        )
        score = np.where(usable, score, np.inf)
        score_min = float(np.min(score))
        if not math.isfinite(score_min):
            return None, 0.0, 0.0

        # The batch stats sum masked fixed-width rows, which drifts from the
        # scalar result by ~1 ULP, and several seed candidates typically
        # converge on the same pupil with near-identical scores — so an
        # argmin over drifted scores can flip between them. Shortlist all
        # near-ties (window far above the drift bound) and re-score them in
        # exact scalar float order with the original first-strict-minimum
        # rule, keeping the emitted center bit-identical to the loop version.
        best_score = float("inf")
        best_center: np.ndarray | None = None
        best_radius = base_r
        best_q = 0.0
        for k in np.flatnonzero(score <= (score_min + 1e-6)):
            verts, vals = self._shape_vertices(g, float(cxs[k]), float(cys[k]), float(rads[k]))
            if len(verts) < 8:
                continue
            c_shape = np.mean(verts, axis=0)
            rr = np.linalg.norm(verts - c_shape[None, :], axis=1)
            rr_mu_k = float(np.mean(rr))
            rr_cv_k = float(np.std(rr) / max(1e-6, rr_mu_k))
            ring_mean_k = float(np.mean(vals))
            center_mean_k = self._integral_patch_mean(
                ii_g, w, h, float(c_shape[0]), float(c_shape[1]), 2
            )
            center_dark_k = self._integral_patch_mean(
                ii_dark, w, h, float(c_shape[0]), float(c_shape[1]), 2
            )
            if not (math.isfinite(center_mean_k) and math.isfinite(center_dark_k)):
                continue
            # DAISMI-like deformable intensity/shape objective.
            score_k = (0.62 * center_mean_k) + (0.38 * ring_mean_k) + (40.0 * rr_cv_k) - (
                18.0 * center_dark_k
            )
            if score_k < best_score:
                contrast = max(0.0, ring_mean_k - center_mean_k)
                shape_term = max(0.0, 1.0 - (3.0 * rr_cv_k))
                best_q = float(np.clip((contrast / 70.0) * shape_term, 0.0, 1.0))
                best_score = score_k
                best_center = np.array([float(c_shape[0]), float(c_shape[1])], dtype=np.float64)
                best_radius = float(max(2.0, rr_mu_k))

        if best_center is None:
            return None, 0.0, 0.0

        if state.center_xy is not None and np.all(np.isfinite(state.center_xy)):
            alpha = float(np.clip(self.cfg.gaze_smoothing_alpha, 0.05, 0.95))
            best_center = (alpha * best_center) + ((1.0 - alpha) * state.center_xy)
        state.center_xy = np.array(best_center, dtype=np.float64)
        state.radius_px = float(best_radius)
        return np.array(best_center, dtype=np.float64), float(best_q), float(best_radius)

    @staticmethod
    def _direction_from_vector(dx: float, dy: float, dead: float = 0.03) -> str:
        ax = abs(float(dx))
        ay = abs(float(dy))
        if ax < dead and ay < dead:
            return "center"
        h = "right" if dx > 0 else "left"
        v = "down" if dy > 0 else "up"
        if ax > (1.8 * ay):
            return h
        if ay > (1.8 * ax):
            return v
        return f"{v}_{h}"

    def _dtbge_displacement(
        self, eye_gray: np.ndarray, center_xy: np.ndarray, radius_px: float, state: _EyeTrackState
    ) -> tuple[np.ndarray, float, str]:
        h, w = eye_gray.shape[:2]
        if h < 10 or w < 10:
            return np.array(state.disp_xy, dtype=np.float64), 0.0, "center"

        thr = float(np.percentile(eye_gray, np.clip(self.cfg.gaze_dark_percentile, 5.0, 45.0)))
        ii_dark = cv2.integral((eye_gray <= thr).astype(np.uint8))

        cx = float(center_xy[0])
        cy = float(center_xy[1])
        r = float(max(2.0, radius_px))
        radials = np.array([0.35 * r, 0.62 * r, 0.92 * r], dtype=np.float64)
        # (16 angles x 3 radials) probe grid; all 3x3 dark-ratio patch means
        # come from one summed-area table instead of 48 slice reductions.
        xs = cx + radials[None, :] * self._db_cos[:, None]
        ys = cy + radials[None, :] * self._db_sin[:, None]
        valid = (xs >= 2) & (ys >= 2) & (xs < (w - 2)) & (ys < (h - 2))
        n = int(np.count_nonzero(valid))
        if n <= 0:
            return np.array(state.disp_xy, dtype=np.float64), 0.0, "center"
        rcx = np.round(xs).astype(np.int64)
        rcy = np.round(ys).astype(np.int64)
        x0 = np.maximum(0, rcx - 1)
        x1 = np.minimum(w, rcx + 2)
        y0 = np.maximum(0, rcy - 1)
        y1 = np.minimum(h, rcy + 2)
        sums = ii_dark[y1, x1] - ii_dark[y0, x1] - ii_dark[y1, x0] + ii_dark[y0, x0]
        dark_ratio = sums / ((x1 - x0) * (y1 - y0))
        # Black pixels negative, white pixels positive.
        signed = 1.0 - (2.0 * np.clip(dark_ratio, 0.0, 1.0))
        contrib_x = (signed * self._db_cos[:, None]).ravel()
        contrib_y = (signed * self._db_sin[:, None]).ravel()
        vflat = valid.ravel()
        # Accumulate sequentially in the original scan order so the float
        # result matches scalar accumulation exactly.
        ex = 0.0
        ey = 0.0
        for k in range(vflat.size):
            if vflat[k]:
                ex += float(contrib_x[k])
                ey += float(contrib_y[k])

        ex /= float(n)
        ey /= float(n)
        gain = float(max(0.01, self.cfg.gaze_dtbge_step_gain))
        dead = 0.03
        sx = 0.0
        sy = 0.0
        if abs(ex) > dead:
            sx = -math.copysign(min(1.0, (abs(ex) - dead) / 0.35), ex)
        if abs(ey) > dead:
            sy = -math.copysign(min(1.0, (abs(ey) - dead) / 0.35), ey)
        step = np.array([gain * sx, gain * sy], dtype=np.float64)
        state.disp_xy = np.clip((0.72 * state.disp_xy) + step, -0.40, 0.40)

        energy = float(np.clip((abs(ex) + abs(ey)) * 1.6, 0.0, 1.0))
        direction = self._direction_from_vector(float(state.disp_xy[0]), float(state.disp_xy[1]))
        return np.array(state.disp_xy, dtype=np.float64), energy, direction

    def _update_calibration(self, state: _EyeTrackState, center_norm: np.ndarray) -> None:
        max_n = int(max(5, self.cfg.gaze_calib_frames))
        c = np.array(center_norm, dtype=np.float64)
        if state.calib_center_xy is None:
            state.calib_center_xy = c
            state.calib_count = 1
            return
        if state.calib_count < max_n:
            n = state.calib_count + 1
            state.calib_center_xy = ((state.calib_center_xy * state.calib_count) + c) / float(n)
            state.calib_count = n

    def estimate(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        if not self._enabled:
            return {}
        if frame_bgr is None or frame_bgr.ndim != 3:
            return {}
        h_img, w_img = frame_bgr.shape[:2]
        if h_img < 40 or w_img < 40:
            return {}

        process_every = max(1, int(self.cfg.gaze_process_every_n))
        self._frame_counter += 1
        if (
            process_every > 1
            and self._last_result
            and ((self._frame_counter - 1) % process_every) != 0
        ):
            return dict(self._last_result)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        detect_every = max(1, int(self.cfg.gaze_detect_every_n))
        need_detect = (
            self._force_detect
            or self._last_face_rect is None
            or self._last_eye_rects is None
            or (self._detect_counter % detect_every) == 0
        )
        self._detect_counter += 1
        face = self._detect_face(gray) if need_detect else self._last_face_rect
        if face is None:
            self._fail_detection()
            return {}
        fx, fy, fw, fh = face
        fx = int(np.clip(fx, 0, w_img - 1))
        fy = int(np.clip(fy, 0, h_img - 1))
        fw = int(np.clip(fw, 1, w_img - fx))
        fh = int(np.clip(fh, 1, h_img - fy))
        face_gray = gray[fy : fy + fh, fx : fx + fw]
        if need_detect:
            eyes = self._detect_eyes(face_gray)
            self._last_eye_rects = eyes if len(eyes) == 2 else None
        eyes = self._last_eye_rects or []
        if len(eyes) != 2:
            self._fail_detection()
            return {}
        self._force_detect = False

        eye_states = [self._left, self._right]
        center_deltas: list[np.ndarray] = []
        disp_parts: list[np.ndarray] = []
        qualities: list[float] = []
        dirs: list[str] = []

        for (ex, ey, ew, eh), state in zip(eyes, eye_states):
            ex = int(np.clip(ex, 0, max(0, fw - 1)))
            ey = int(np.clip(ey, 0, max(0, fh - 1)))
            ew = int(np.clip(ew, 1, fw - ex))
            eh = int(np.clip(eh, 1, fh - ey))
            eye_gray = face_gray[ey : ey + eh, ex : ex + ew]
            center_xy, q_center, r_eye = self._daismi_center(eye_gray, state)
            if center_xy is None:
                continue
            center_norm = np.array(
                [center_xy[0] / max(1.0, float(ew)), center_xy[1] / max(1.0, float(eh))],
                dtype=np.float64,
            )
            self._update_calibration(state, center_norm)
            if state.calib_center_xy is None:
                continue
            delta = center_norm - state.calib_center_xy
            disp_xy, q_dtbge, direction = self._dtbge_displacement(
                eye_gray=eye_gray,
                center_xy=center_xy,
                radius_px=r_eye,
                state=state,
            )
            center_deltas.append(delta)
            disp_parts.append(disp_xy)
            qualities.append(0.70 * q_center + 0.30 * q_dtbge)
            dirs.append(direction)

        if not center_deltas:
            self._fail_detection()
            return {}

        delta_xy = np.mean(np.vstack(center_deltas), axis=0)
        disp_xy = np.mean(np.vstack(disp_parts), axis=0) if disp_parts else np.zeros(2, dtype=np.float64)

        # DTBGE displacement + DAISMI drift produce a normalized gaze point.
        gaze_x = float(np.clip(0.5 + (1.9 * delta_xy[0]) + disp_xy[0], 0.0, 1.0))
        gaze_y = float(np.clip(0.5 + (1.9 * delta_xy[1]) + disp_xy[1], 0.0, 1.0))
        quality = float(np.clip(np.mean(np.array(qualities, dtype=np.float64)), 0.0, 1.0))
        direction = self._direction_from_vector(
            dx=float((1.9 * delta_xy[0]) + disp_xy[0]),
            dy=float((1.9 * delta_xy[1]) + disp_xy[1]),
            dead=0.03,
        )

        # Visual-angle definition used for benchmarking in the protocol.
        fpx = float(max(120.0, self.cfg.gaze_focal_px if self.cfg.gaze_focal_px > 0 else (0.9 * w_img)))
        ax = float(math.degrees(math.atan2((gaze_x - 0.5) * w_img, fpx)))
        ay = float(math.degrees(math.atan2((gaze_y - 0.5) * h_img, fpx)))
        a = float(math.sqrt((ax * ax) + (ay * ay)))
        acc2 = float(1.0 if a <= 2.0 else 0.0)

        result = {
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
            "quality": quality,
            "direction": direction if direction else (dirs[0] if dirs else "center"),
            "visual_angle_deg": a,
            "visual_angle_x_deg": ax,
            "visual_angle_y_deg": ay,
            "acc_le_2deg": acc2,
        }
        self._last_result = result
        return result

    def _fail_detection(self) -> None:
        """Force a fresh Haar detection on the next frame after any miss."""
        self._force_detect = True
        self._last_result = {}


class FeatureExtractor(StoppableWorker):
    FOREHEAD = [10, 338, 297, 332, 284, 251, 389, 356]
    LEFT_CHEEK = [50, 205, 187, 147, 213, 192]
    RIGHT_CHEEK = [280, 425, 411, 376, 433, 416]
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    LEFT_IRIS = [468, 469, 470, 471, 472]
    RIGHT_IRIS = [473, 474, 475, 476, 477]
    # 7 stable face points: temples, inner eye corners, mouth corners, nose tip.
    HEAD_POSE_IDX = [234, 454, 133, 362, 61, 291, 1]
    HEAD_POSE_MODEL_MM = np.array(
        [
            [-70.0, 18.0, -34.0],     # left temple
            [70.0, 18.0, -34.0],      # right temple
            [-22.0, 16.0, -24.0],     # left inner eye corner
            [22.0, 16.0, -24.0],      # right inner eye corner
            [-30.0, -30.0, -22.0],    # left mouth corner
            [30.0, -30.0, -22.0],     # right mouth corner
            [0.0, 0.0, 0.0],          # nose tip
        ],
        dtype=np.float64,
    )

    def __init__(self, bus: MessageBus, cfg: FeatureConfig, stats: RuntimeStats):
        super().__init__(name="feature_extractor", stats=stats, health_bus=bus)
        self.bus = bus
        self.cfg = cfg
        self._frame_q = self.bus.subscribe("frames", maxsize=5)
        self._state = _LandmarkState()
        self._gaze_tracker = InceKimGazeTracker(cfg)

    def _run(self) -> None:
        mp_face = mp.solutions.face_mesh
        with mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=self.cfg.min_detection_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        ) as face_mesh:
            while not self._stop_event.is_set():
                self.stats.set_backlog(self.name, self._frame_q.qsize())
                try:
                    frame_msg = self._frame_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                tic = time.perf_counter()
                self._handle_frame(face_mesh, frame_msg)
                self.stats.record_latency(self.name, (time.perf_counter() - tic) * 1000.0)

    def _handle_frame(self, face_mesh: Any, frame_msg: FrameMessage) -> None:
        frame = frame_msg.frame
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gaze_proto = self._gaze_tracker.estimate(frame)
        face_result = face_mesh.process(rgb)
        if not face_result.multi_face_landmarks:
            self._state.points_norm = None
            self.bus.publish(
                "landmark_quality",
                LandmarkQualityMessage(
                    frame_index=frame_msg.frame_index,
                    timestamp=frame_msg.timestamp,
                    face_present=False,
                    tracking_confidence=0.0,
                    landmark_jitter=1.0,
                    head_pose_quality=None,
                    iris_quality=None,
                    gaze_quality=(
                        float(gaze_proto["quality"]) if "quality" in gaze_proto else None
                    ),
                ),
            )
            self.bus.publish(
                "landmarks",
                LandmarkMessage(
                    frame_index=frame_msg.frame_index,
                    timestamp=frame_msg.timestamp,
                    frame_width=w,
                    frame_height=h,
                    face_present=False,
                    tracking_confidence=0.0,
                    landmark_jitter=1.0,
                    gaze_estimate_x=float(gaze_proto["gaze_x"]) if "gaze_x" in gaze_proto else None,
                    gaze_estimate_y=float(gaze_proto["gaze_y"]) if "gaze_y" in gaze_proto else None,
                    gaze_estimate_quality=(
                        float(gaze_proto["quality"]) if "quality" in gaze_proto else None
                    ),
                    gaze_direction=str(gaze_proto["direction"]) if "direction" in gaze_proto else None,
                    gaze_visual_angle_deg=(
                        float(gaze_proto["visual_angle_deg"])
                        if "visual_angle_deg" in gaze_proto
                        else None
                    ),
                    gaze_visual_angle_x_deg=(
                        float(gaze_proto["visual_angle_x_deg"])
                        if "visual_angle_x_deg" in gaze_proto
                        else None
                    ),
                    gaze_visual_angle_y_deg=(
                        float(gaze_proto["visual_angle_y_deg"])
                        if "visual_angle_y_deg" in gaze_proto
                        else None
                    ),
                ),
            )
            return

        lm = face_result.multi_face_landmarks[0].landmark
        points_norm = np.array([[p.x, p.y] for p in lm], dtype=np.float32)
        points_px = np.column_stack(
            (
                np.clip(points_norm[:, 0] * w, 0, w - 1),
                np.clip(points_norm[:, 1] * h, 0, h - 1),
            )
        ).astype(np.int32)

        jitter = self._landmark_jitter(points_norm)
        confidence = max(0.0, min(1.0, 1.0 - jitter * 25.0))
        self._state.points_norm = points_norm

        rois = {
            "forehead": points_px[self.FOREHEAD],
            "left_cheek": points_px[self.LEFT_CHEEK],
            "right_cheek": points_px[self.RIGHT_CHEEK],
        }
        interocular_px = float(np.linalg.norm(points_px[33] - points_px[263]))
        pose_yaw, pose_pitch, pose_roll, pose_dist_cm, pose_quality = self._solve_head_pose(points_norm, w, h)
        yaw_deg, pitch_deg = pose_yaw, pose_pitch
        pose_ok = (
            yaw_deg is not None
            and pitch_deg is not None
            and math.isfinite(float(yaw_deg))
            and math.isfinite(float(pitch_deg))
            and abs(float(yaw_deg)) <= 70.0
            and abs(float(pitch_deg)) <= 70.0
            and pose_quality is not None
            and math.isfinite(float(pose_quality))
            and float(pose_quality) >= 0.20
        )
        if not pose_ok:
            yaw_deg, pitch_deg = self._estimate_head_orientation(points_norm)
        iris_x, iris_y, iris_quality = self._estimate_iris_gaze(points_norm)
        gaze_x = iris_x
        gaze_y = iris_y
        gaze_quality = iris_quality
        gaze_dir: str | None = None
        gaze_angle_deg: float | None = None
        gaze_ax_deg: float | None = None
        gaze_ay_deg: float | None = None
        if gaze_proto:
            gx = gaze_proto.get("gaze_x")
            gy = gaze_proto.get("gaze_y")
            gq = gaze_proto.get("quality")
            if gx is not None and gy is not None:
                gaze_x = float(gx)
                gaze_y = float(gy)
                if gq is not None and math.isfinite(float(gq)):
                    gaze_quality = float(gq)
                elif gaze_quality is None:
                    gaze_quality = 0.0
            if gaze_proto.get("direction") is not None:
                gaze_dir = str(gaze_proto["direction"])
            if gaze_proto.get("visual_angle_deg") is not None:
                gaze_angle_deg = float(gaze_proto["visual_angle_deg"])
            if gaze_proto.get("visual_angle_x_deg") is not None:
                gaze_ax_deg = float(gaze_proto["visual_angle_x_deg"])
            if gaze_proto.get("visual_angle_y_deg") is not None:
                gaze_ay_deg = float(gaze_proto["visual_angle_y_deg"])
        ear = self._compute_mean_ear(points_norm)

        self.bus.publish(
            "landmark_quality",
            LandmarkQualityMessage(
                frame_index=frame_msg.frame_index,
                timestamp=frame_msg.timestamp,
                face_present=True,
                tracking_confidence=float(confidence),
                landmark_jitter=float(jitter),
                head_pose_quality=pose_quality,
                iris_quality=iris_quality,
                gaze_quality=gaze_quality,
            ),
        )
        self.bus.publish(
            "landmarks",
            LandmarkMessage(
                frame_index=frame_msg.frame_index,
                timestamp=frame_msg.timestamp,
                frame_width=w,
                frame_height=h,
                face_present=True,
                tracking_confidence=float(confidence),
                landmark_jitter=float(jitter),
                roi_polygons=rois,
                face_landmarks_norm=points_norm,
                interocular_px=interocular_px,
                approx_yaw_deg=yaw_deg,
                approx_pitch_deg=pitch_deg,
                approx_roll_deg=pose_roll,
                head_pose_quality=pose_quality,
                distance_pose_cm=pose_dist_cm,
                iris_gaze_x=iris_x,
                iris_gaze_y=iris_y,
                iris_quality=iris_quality,
                gaze_estimate_x=gaze_x,
                gaze_estimate_y=gaze_y,
                gaze_estimate_quality=gaze_quality,
                gaze_direction=gaze_dir,
                gaze_visual_angle_deg=gaze_angle_deg,
                gaze_visual_angle_x_deg=gaze_ax_deg,
                gaze_visual_angle_y_deg=gaze_ay_deg,
                eye_aspect_ratio=ear,
            ),
        )

    @staticmethod
    def _estimate_head_orientation(points_norm: np.ndarray) -> tuple[float | None, float | None]:
        try:
            left_eye = points_norm[33]
            right_eye = points_norm[263]
            nose = points_norm[1]
        except Exception:
            return None, None
        eye_center = (left_eye + right_eye) / 2.0
        eye_w = float(np.linalg.norm(right_eye - left_eye)) + 1e-6
        yaw_deg = float((nose[0] - eye_center[0]) / eye_w * 35.0)
        # Neutral faces naturally have nose below eye-center; remove this baseline
        # so "on-screen" gaze is not biased to false.
        neutral_pitch_ratio = 0.42
        pitch_deg = float((((nose[1] - eye_center[1]) / eye_w) - neutral_pitch_ratio) * 45.0)
        return yaw_deg, pitch_deg

    @classmethod
    def _solve_head_pose(
        cls, points_norm: np.ndarray, frame_w: int, frame_h: int
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        if points_norm is None or points_norm.shape[0] <= max(cls.HEAD_POSE_IDX):
            return None, None, None, None, None
        image_points = np.array(
            [[points_norm[i, 0] * frame_w, points_norm[i, 1] * frame_h] for i in cls.HEAD_POSE_IDX],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(image_points)):
            return None, None, None, None, None

        focal = float(frame_w) * 0.95
        cam = np.array(
            [
                [focal, 0.0, float(frame_w) / 2.0],
                [0.0, focal, float(frame_h) / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = np.zeros((4, 1), dtype=np.float64)
        try:
            ok, rvec, tvec = cv2.solvePnP(
                cls.HEAD_POSE_MODEL_MM,
                image_points,
                cam,
                dist,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            return None, None, None, None, None
        if not ok:
            return None, None, None, None, None

        rot, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = cls._rotation_matrix_to_euler_deg(rot)
        if any(v is None for v in [pitch, yaw, roll]):
            return None, None, None, None, None

        proj, _ = cv2.projectPoints(cls.HEAD_POSE_MODEL_MM, rvec, tvec, cam, dist)
        reproj = np.squeeze(proj, axis=1)
        reproj_err = float(np.mean(np.linalg.norm(reproj - image_points, axis=1)))
        quality = float(max(0.0, min(1.0, 1.0 - (reproj_err / 14.0))))

        z_mm = float(tvec[2][0])
        distance_cm = z_mm / 10.0 if z_mm > 0.0 else None
        if distance_cm is not None and not (20.0 <= distance_cm <= 140.0):
            distance_cm = None

        return float(yaw), float(pitch), float(roll), distance_cm, quality

    @staticmethod
    def _rotation_matrix_to_euler_deg(r: np.ndarray) -> tuple[float | None, float | None, float | None]:
        if r.shape != (3, 3):
            return None, None, None
        sy = math.sqrt(float(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0]))
        singular = sy < 1e-6
        if not singular:
            x = math.atan2(float(r[2, 1]), float(r[2, 2]))
            y = math.atan2(float(-r[2, 0]), sy)
            z = math.atan2(float(r[1, 0]), float(r[0, 0]))
        else:
            x = math.atan2(float(-r[1, 2]), float(r[1, 1]))
            y = math.atan2(float(-r[2, 0]), sy)
            z = 0.0
        return math.degrees(x), math.degrees(y), math.degrees(z)

    @classmethod
    def _estimate_iris_gaze(
        cls, points_norm: np.ndarray
    ) -> tuple[float | None, float | None, float | None]:
        if points_norm is None or points_norm.shape[0] <= 477:
            return None, None, None
        try:
            left_center = np.mean(points_norm[cls.LEFT_IRIS], axis=0)
            right_center = np.mean(points_norm[cls.RIGHT_IRIS], axis=0)
        except Exception:
            return None, None, None

        left_x = cls._ratio_in_segment(float(left_center[0]), float(points_norm[33, 0]), float(points_norm[133, 0]))
        right_x = cls._ratio_in_segment(float(right_center[0]), float(points_norm[362, 0]), float(points_norm[263, 0]))
        left_y = cls._ratio_in_segment(float(left_center[1]), float(points_norm[159, 1]), float(points_norm[145, 1]))
        right_y = cls._ratio_in_segment(float(right_center[1]), float(points_norm[386, 1]), float(points_norm[374, 1]))

        xs = [v for v in [left_x, right_x] if v is not None]
        ys = [v for v in [left_y, right_y] if v is not None]
        if not xs or not ys:
            return None, None, None

        iris_x = float(np.mean(np.array(xs, dtype=np.float64)))
        iris_y = float(np.mean(np.array(ys, dtype=np.float64)))
        # Proximity to image center in normalized eye coordinates.
        quality = float(max(0.0, 1.0 - (abs(iris_x - 0.5) + abs(iris_y - 0.5))))
        return iris_x, iris_y, quality

    @staticmethod
    def _ratio_in_segment(value: float, a: float, b: float) -> float | None:
        lo = min(a, b)
        hi = max(a, b)
        span = hi - lo
        if span < 1e-6:
            return None
        return float(np.clip((value - lo) / span, 0.0, 1.0))

    def _compute_mean_ear(self, points_norm: np.ndarray) -> float | None:
        left = self._ear(points_norm, self.LEFT_EYE)
        right = self._ear(points_norm, self.RIGHT_EYE)
        if left is None or right is None:
            return None
        return float((left + right) / 2.0)

    @staticmethod
    def _ear(points_norm: np.ndarray, idxs: list[int]) -> float | None:
        try:
            p1, p2, p3, p4, p5, p6 = [points_norm[i] for i in idxs]
        except Exception:
            return None
        horiz = float(np.linalg.norm(p1 - p4))
        if horiz < 1e-6:
            return None
        vert = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
        return vert / (2.0 * horiz)

    def _landmark_jitter(self, points_norm: np.ndarray) -> float:
        if self._state.points_norm is None:
            return 0.0
        dif = points_norm - self._state.points_norm
        return float(np.mean(np.linalg.norm(dif, axis=1)))


