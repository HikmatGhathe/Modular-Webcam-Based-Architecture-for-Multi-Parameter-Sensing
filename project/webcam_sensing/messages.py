from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


@dataclass(slots=True)
class FrameMessage:
    frame_index: int
    timestamp: float
    frame: np.ndarray


@dataclass(slots=True)
class CaptureQualityMessage:
    timestamp: float
    effective_fps: float
    jitter_ms: float
    frame_index: int


@dataclass(slots=True)
class LandmarkMessage:
    frame_index: int
    timestamp: float
    frame_width: int
    frame_height: int
    face_present: bool
    tracking_confidence: float
    landmark_jitter: float
    roi_polygons: dict[str, np.ndarray] = field(default_factory=dict)
    face_landmarks_norm: np.ndarray | None = None
    interocular_px: float | None = None
    approx_yaw_deg: float | None = None
    approx_pitch_deg: float | None = None
    approx_roll_deg: float | None = None
    head_pose_quality: float | None = None
    distance_pose_cm: float | None = None
    iris_gaze_x: float | None = None
    iris_gaze_y: float | None = None
    iris_quality: float | None = None
    gaze_estimate_x: float | None = None
    gaze_estimate_y: float | None = None
    gaze_estimate_quality: float | None = None
    gaze_direction: str | None = None
    gaze_visual_angle_deg: float | None = None
    gaze_visual_angle_x_deg: float | None = None
    gaze_visual_angle_y_deg: float | None = None
    eye_aspect_ratio: float | None = None


@dataclass(slots=True)
class ModuleControlMessage:
    timestamp: float
    rppg_enabled: bool
    behavior_enabled: bool
    reason: str


@dataclass(slots=True)
class RPPGEstimateMessage:
    frame_index: int
    timestamp: float
    state: str
    heart_rate_bpm: float | None
    quality_db: float
    reason: str
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BehaviorEstimateMessage:
    frame_index: int
    timestamp: float
    state: str
    posture_state: str | None
    posture_score: float | None
    gaze_on_screen_ratio: float | None
    blink_rate_per_min: float | None
    viewing_distance_cm: float | None
    quality: float
    reason: str
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FeedbackMessage:
    timestamp: float
    level: str
    text: str
    details: str = ""
    category: str = ""


@dataclass(slots=True)
class MonitorMessage:
    timestamp: float
    stats: dict[str, Any]


@dataclass(slots=True)
class LandmarkQualityMessage:
    frame_index: int
    timestamp: float
    face_present: bool
    tracking_confidence: float
    landmark_jitter: float
    head_pose_quality: float | None
    iris_quality: float | None
    gaze_quality: float | None


@dataclass(slots=True)
class PromptCommandMessage:
    timestamp: float
    priority: int
    feedback: FeedbackMessage
    source: str = "adaptation_engine"


@dataclass(slots=True)
class FeedbackEventMessage:
    timestamp: float
    priority: int
    feedback: FeedbackMessage
    source: str = "adaptation_engine"


@dataclass(slots=True)
class PrivacyPolicyMessage:
    timestamp: float
    diagnostics_enabled: bool
    diagnostics_opt_in: bool
    raw_video_storage_default: bool
    diagnostics_duration_sec: float
    policy_text: str


@dataclass(slots=True)
class UserStateMessage:
    timestamp: float
    state: str
    reason: str
    recent_prompt_category: str


@dataclass(slots=True)
class CameraControlMessage:
    timestamp: float
    command: str  # pause | resume | set_fps
    duration_sec: float = 0.0
    desired_fps: float | None = None
    reason: str = ""


@dataclass(slots=True)
class RuntimeCommandMessage:
    timestamp: float
    action: str  # start | stop
    source: str = "ui"


class RuntimeState(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    DEGRADED = "degraded"
    FAILED = "failed"
    SHUTTING_DOWN = "shutting_down"


@dataclass(slots=True)
class RuntimeStateMessage:
    timestamp: float
    state: RuntimeState
    reason: str


@dataclass(slots=True)
class WorkerHealthMessage:
    timestamp: float
    worker_name: str
    status: str  # starting | running | stopped | failed
    detail: str = ""
