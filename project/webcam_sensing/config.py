from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class CaptureConfig:
    source: str | int = 0
    desired_fps: float = 30.0
    frame_width: int | None = None
    frame_height: int | None = None
    in_memory_horizon_sec: float = 3.0
    quality_publish_sec: float = 0.5


@dataclass(slots=True)
class FeatureConfig:
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    gaze_method: str = "ince_kim_2011"
    gaze_face_scale_factor: float = 1.1
    gaze_face_min_neighbors: int = 5
    gaze_eye_scale_factor: float = 1.05
    gaze_eye_min_neighbors: int = 4
    gaze_dark_percentile: float = 25.0
    gaze_template_radius_ratio: float = 0.26
    gaze_dtbge_step_gain: float = 0.11
    gaze_smoothing_alpha: float = 0.35
    gaze_calib_frames: int = 45
    gaze_focal_px: float = 900.0
    gaze_detect_every_n: int = 3
    gaze_detect_downscale: float = 0.5
    gaze_process_every_n: int = 1


@dataclass(slots=True)
class RPPGConfig:
    window_sec: float = 6.0
    startup_window_sec: float = 4.0
    update_sec: float = 1.0
    min_valid_fraction: float = 0.8
    startup_min_valid_fraction: float = 0.65
    pos_segment_sec: float = 1.6
    pos_detrend_lambda: float = 100.0
    pos_band_low_hz: float = 0.75
    pos_band_high_hz: float = 3.0
    min_patch_coverage: float = 0.5
    min_valid_rois: int = 1
    hr_min_bpm: float = 42.0
    hr_max_bpm: float = 180.0
    min_tracking_confidence: float = 0.35
    max_landmark_jitter: float = 0.03
    min_quality_db: float = -3.5
    hard_quality_gate: bool = False
    allow_stale_output: bool = True
    stale_hold_sec: float = 12.0


@dataclass(slots=True)
class BehaviorConfig:
    window_sec: float = 20.0
    update_sec: float = 1.0
    min_valid_fraction: float = 0.7
    min_tracking_confidence: float = 0.35
    max_landmark_jitter: float = 0.05
    blink_ear_threshold: float = 0.21
    blink_min_observation_sec: float = 6.0
    min_blink_sec: float = 0.05
    max_blink_sec: float = 0.5
    min_blink_interval_sec: float = 0.12
    gaze_window_sec: float = 6.0
    gaze_yaw_thresh_deg: float = 18.0
    gaze_pitch_thresh_deg: float = 22.0
    gaze_iris_center_tol_x: float = 0.19
    gaze_iris_center_tol_y: float = 0.24
    gaze_on_screen_visual_angle_deg: float = 14.0
    gaze_min_quality: float = 0.15
    posture_forward_pitch_deg: float = 12.0
    posture_downward_pitch_deg: float = 18.0
    posture_neutral_band_deg: float = 6.0
    posture_sustain_sec: float = 2.5
    posture_baseline_sec: float = 18.0
    posture_min_ratio: float = 0.65
    posture_yaw_guard_deg: float = 30.0
    blink_hysteresis: float = 0.016


@dataclass(slots=True)
class PolicyConfig:
    publish_sec: float = 0.5
    min_fps_for_rppg: float = 8.0
    max_jitter_ms_for_rppg: float = 80.0
    face_timeout_sec: float = 3.0


@dataclass(slots=True)
class LifecycleConfig:
    heartbeat_sec: float = 2.0
    start_paused: bool = False


@dataclass(slots=True)
class UserLoopConfig:
    publish_sec: float = 2.0
    enable_camera_commands: bool = False
    pause_on_eye_prompt_sec: float = 0.0


@dataclass(slots=True)
class AdaptationConfig:
    persistence_windows: int = 2
    prompt_cooldown_sec: float = 20.0
    hr_low_bpm: float = 50.0
    hr_high_bpm: float = 110.0
    min_blink_rate_per_min: float = 10.0
    max_viewing_distance_close_cm: float = 45.0
    min_gaze_ratio_for_eye_strain: float = 0.85


@dataclass(slots=True)
class MonitorConfig:
    publish_sec: float = 2.0


@dataclass(slots=True)
class DiagnosticsConfig:
    enabled: bool = False
    duration_sec: float = 30.0
    output_dir: str = "outputs/diagnostics"
    filename_prefix: str = "capture"
    target_fps: float = 20.0


@dataclass(slots=True)
class ExportConfig:
    enabled: bool = True
    output_dir: str = "outputs/metrics"
