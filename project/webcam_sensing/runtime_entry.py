from __future__ import annotations

import argparse
import logging
import queue
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import mediapipe as mp
import numpy as np

# Allow direct execution (`python runtime_entry.py`) by adding project root to sys.path.
if __package__ in (None, ""):
    _project_root = Path(__file__).resolve().parents[1]
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

from webcam_sensing.config import (
    AdaptationConfig,
    BehaviorConfig,
    CaptureConfig,
    DiagnosticsConfig,
    ExportConfig,
    FeatureConfig,
    LifecycleConfig,
    MonitorConfig,
    PolicyConfig,
    RPPGConfig,
    UserLoopConfig,
)
from webcam_sensing.messages import (
    BehaviorEstimateMessage,
    CaptureQualityMessage,
    FeedbackMessage,
    FrameMessage,
    ModuleControlMessage,
    MonitorMessage,
    PrivacyPolicyMessage,
    RPPGEstimateMessage,
    RuntimeCommandMessage,
    RuntimeState,
    RuntimeStateMessage,
    UserStateMessage,
    WorkerHealthMessage,
)
from webcam_sensing.plugins.registry import ModulePluginRegistry
from webcam_sensing.runtime.state import CaptureTimebase, RuntimeStats
from webcam_sensing.runtime.worker import StoppableWorker
from webcam_sensing.transport.bus import StreamBus
from webcam_sensing.transport.scheduler import QueuePolicy, SchedulerQueues

from webcam_sensing.capture.service import CaptureService
from webcam_sensing.features.service import FeatureExtractor as FeatureExtractorV2
from webcam_sensing.policy.controller import PolicyController as PolicyControllerV2
from webcam_sensing.lifecycle.manager import LifecycleManager as LifecycleManagerV2
from webcam_sensing.rppg.modules import (
    RPPGDummyModule as RPPGDummyModuleV2,
    RPPGPOSModule as RPPGPOSModuleV2,
)
from webcam_sensing.behavior.modules import (
    BehaviorDummyModule as BehaviorDummyModuleV2,
    BehaviorModule as BehaviorModuleV2,
)
from webcam_sensing.adaptation.service import (
    AdaptationEngine as AdaptationEngineV2,
    PromptScheduler as PromptSchedulerV2,
    TranslationAdapter as TranslationAdapterV2,
)
from webcam_sensing.system.services import (
    DiagnosticsRecorder as DiagnosticsRecorderV2,
    MetricsExporter as MetricsExporterV2,
    PrivacyPolicyManager as PrivacyPolicyManagerV2,
    RuntimeMonitor as RuntimeMonitorV2,
    UserBehaviorLoop as UserBehaviorLoopV2,
)
from webcam_sensing.ui.dashboard import DashboardUI
from webcam_sensing.plugins.defaults import register_default_plugins


# Legacy compatibility aliases. Canonical implementations live under webcam_sensing/*.
FeatureExtractor = FeatureExtractorV2
PolicyController = PolicyControllerV2
LifecycleManager = LifecycleManagerV2
RPPGPOSModule = RPPGPOSModuleV2
RPPGDummyModule = RPPGDummyModuleV2
BehaviorModule = BehaviorModuleV2
BehaviorDummyModule = BehaviorDummyModuleV2
AdaptationEngine = AdaptationEngineV2
PromptScheduler = PromptSchedulerV2
TranslationAdapter = TranslationAdapterV2
PrivacyPolicyManager = PrivacyPolicyManagerV2
UserBehaviorLoop = UserBehaviorLoopV2
RuntimeMonitor = RuntimeMonitorV2
DiagnosticsRecorder = DiagnosticsRecorderV2
MetricsExporter = MetricsExporterV2

LOG = logging.getLogger("webcam_sensing.runtime")

class GuiBridge:
    """
    Presentation adapter for C4: subscribes to bus streams and applies UI updates.
    Keeps translation/presentation concerns out of main orchestration.
    """

    def __init__(self, scheduler: SchedulerQueues, ui: DashboardUI | None):
        self.ui = ui
        self._cq_q = scheduler.subscribe("capture_quality", maxsize=20, consumer="gui_capture")
        self._ctrl_q = scheduler.subscribe("module_control", maxsize=20, consumer="gui_control")
        self._runtime_state_q = scheduler.subscribe("runtime_state", maxsize=20, consumer="gui_runtime_state")
        self._health_q = scheduler.subscribe("worker_health", maxsize=30, consumer="gui_worker_health")
        self._frame_q = scheduler.subscribe("frames", maxsize=2, consumer="gui_preview")
        self._rppg_q = scheduler.subscribe("rppg_estimates", maxsize=50, consumer="gui_rppg")
        self._behavior_q = scheduler.subscribe("behavior_estimates", maxsize=50, consumer="gui_behavior")
        self._feedback_q = scheduler.subscribe("feedback", maxsize=50, consumer="gui_feedback")
        self._monitor_q = scheduler.subscribe("monitor", maxsize=10, consumer="gui_monitor")
        self._privacy_q = scheduler.subscribe("privacy_policy", maxsize=10, consumer="gui_privacy")
        self._user_state_q = scheduler.subscribe("user_state", maxsize=10, consumer="gui_user")

    def drain_once(self) -> None:
        _drain_frames(self._frame_q, self.ui)
        _drain_capture_quality(self._cq_q, self.ui)
        _drain_controls(self._ctrl_q, self.ui)
        _drain_runtime_state(self._runtime_state_q, self.ui)
        _drain_worker_health(self._health_q, self.ui)
        _drain_rppg(self._rppg_q, self.ui)
        _drain_behavior(self._behavior_q, self.ui)
        _drain_feedback(self._feedback_q, self.ui)
        _drain_monitor(self._monitor_q, self.ui)
        _drain_privacy(self._privacy_q, self.ui)
        _drain_user_state(self._user_state_q, self.ui)


def _parse_source(raw: str) -> str | int:
    return int(raw) if raw.isdigit() else raw


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Single-file modular webcam system with POS rPPG + behavioral modules + UI"
    )
    p.add_argument("--source", type=str, default="0", help="Camera index or video file")
    p.add_argument("--frame-width", type=int, default=1280, help="Requested camera frame width (ignored for video files; camera falls back to nearest supported mode). 0 = camera default.")
    p.add_argument("--frame-height", type=int, default=720, help="Requested camera frame height (ignored for video files; camera falls back to nearest supported mode). 0 = camera default.")
    p.add_argument("--window-sec", type=float, default=6.0, help="rPPG window seconds")
    p.add_argument("--update-sec", type=float, default=1.0, help="rPPG update interval")
    p.add_argument("--min-quality-db", type=float, default=-3.5, help="Minimum rPPG quality threshold")
    p.add_argument("--hard-quality-gate", action="store_true", help="Use hard quality gating (emit no_estimate on low quality)")
    p.add_argument("--disable-stale-output", action="store_true", help="Disable stale HR fallback on temporary estimation failures")
    p.add_argument("--stale-hold-sec", type=float, default=12.0, help="How long to reuse last HR when estimate is unavailable")
    p.add_argument(
        "--enable-adaptive-camera-control",
        action="store_true",
        help="Allow user-loop module to emit camera_control commands (off by default).",
    )
    p.add_argument(
        "--eye-break-pause-sec",
        type=float,
        default=0.0,
        help="If adaptive camera control is enabled, pause capture this many seconds on eye-strain prompts.",
    )
    p.add_argument("--rppg-plugin", type=str, default="pos", help="rPPG plugin: pos|dummy")
    p.add_argument("--behavior-plugin", type=str, default="default", help="Behavior plugin: default|dummy")
    p.add_argument("--enable-diagnostics", action="store_true", help="Explicitly enable time-limited local debug capture")
    p.add_argument("--diag-duration-sec", type=float, default=30.0, help="Diagnostics capture duration seconds")
    p.add_argument("--diag-output-dir", type=str, default="outputs/diagnostics", help="Diagnostics output directory")
    p.add_argument("--disable-metrics-export", action="store_true", help="Disable monitor metrics export files")
    p.add_argument("--metrics-output-dir", type=str, default="outputs/metrics", help="Metrics output directory")
    p.add_argument(
        "--verbose-stream-logs",
        action="store_true",
        help="Print per-update rPPG/behavior/feedback stream logs.",
    )
    p.add_argument(
        "--gaze-method",
        type=str,
        default="ince_kim_2011",
        choices=["ince_kim_2011", "mediapipe_iris"],
        help="Gaze frontend: Ince&Kim-style classical pipeline or MediaPipe iris fallback.",
    )
    p.add_argument("--gaze-calib-frames", type=int, default=45, help="Frames used to build neutral gaze calibration center.")
    p.add_argument("--gaze-dark-percentile", type=float, default=25.0, help="Dark p-tile percentile for pupil binarization.")
    p.add_argument("--gaze-template-radius-ratio", type=float, default=0.26, help="Initial DAISMI template radius ratio to eye box.")
    p.add_argument("--gaze-dtbge-step-gain", type=float, default=0.11, help="DTBGE displacement gain per directional decision.")
    p.add_argument("--gaze-smoothing-alpha", type=float, default=0.35, help="Temporal smoothing for DAISMI pseudo-center.")
    p.add_argument("--gaze-focal-px", type=float, default=900.0, help="Focal length proxy (px) for visual-angle calculation.")
    p.add_argument("--gaze-onscreen-angle-deg", type=float, default=14.0, help="On-screen threshold on visual-angle error (deg).")
    p.add_argument("--gaze-min-quality", type=float, default=0.15, help="Minimum gaze quality to trust classical gaze output.")
    p.add_argument("--gaze-window-sec", type=float, default=6.0, help="Behavioral gaze aggregation window (seconds).")
    p.add_argument("--gaze-detect-every-n", type=int, default=3, help="Run Haar face/eye detection every Nth gaze frame (cached rects between).")
    p.add_argument("--gaze-detect-downscale", type=float, default=0.5, help="Downscale factor for Haar face detection (0.25-1.0).")
    p.add_argument("--gaze-process-every-n", type=int, default=1, help="Run the classical gaze pipeline every Nth frame (1 = every frame).")
    p.add_argument(
        "--workload-config",
        type=str,
        default="c4",
        choices=["c1", "c2", "c3", "c4"],
        help="Runtime workload: c1=capture, c2=capture+landmarks, c3=capture+landmarks+rppg, c4=full system.",
    )
    p.add_argument(
        "--max-runtime-sec",
        type=float,
        default=0.0,
        help="Auto-stop runtime after this many seconds (0 disables).",
    )
    p.add_argument("--no-ui", action="store_true", help="Run without Tk dashboard UI")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=(logging.DEBUG if args.verbose_stream_logs else logging.INFO),
        format="%(message)s",
        force=True,
    )
    workload = str(args.workload_config).strip().lower()
    max_runtime_sec = float(max(0.0, args.max_runtime_sec))
    bus = StreamBus()
    scheduler = SchedulerQueues(
        bus,
        policies={
            "frames": QueuePolicy(topic="frames", default_maxsize=6),
            "capture_quality": QueuePolicy(topic="capture_quality", default_maxsize=20),
            "landmarks": QueuePolicy(topic="landmarks", default_maxsize=10),
            "landmark_quality": QueuePolicy(topic="landmark_quality", default_maxsize=10),
            "module_control": QueuePolicy(topic="module_control", default_maxsize=20),
            "runtime_state": QueuePolicy(topic="runtime_state", default_maxsize=12),
            "worker_health": QueuePolicy(topic="worker_health", default_maxsize=30),
            "lifecycle_commands": QueuePolicy(topic="lifecycle_commands", default_maxsize=12),
            "rppg_estimates": QueuePolicy(topic="rppg_estimates", default_maxsize=50),
            "behavior_estimates": QueuePolicy(topic="behavior_estimates", default_maxsize=50),
            "feedback_events": QueuePolicy(topic="feedback_events", default_maxsize=20),
            "prompt_commands": QueuePolicy(topic="prompt_commands", default_maxsize=20),
            "feedback": QueuePolicy(topic="feedback", default_maxsize=50),
            "monitor": QueuePolicy(topic="monitor", default_maxsize=10),
            "privacy_policy": QueuePolicy(topic="privacy_policy", default_maxsize=10),
            "privacy_commands": QueuePolicy(topic="privacy_commands", default_maxsize=8),
            "user_state": QueuePolicy(topic="user_state", default_maxsize=10),
            "camera_control": QueuePolicy(topic="camera_control", default_maxsize=8),
            "runtime_commands": QueuePolicy(topic="runtime_commands", default_maxsize=8),
        },
    )
    stats = RuntimeStats()

    capture_cfg = CaptureConfig(
        source=_parse_source(args.source),
        frame_width=int(args.frame_width) if int(args.frame_width) > 0 else None,
        frame_height=int(args.frame_height) if int(args.frame_height) > 0 else None,
    )
    feature_cfg = FeatureConfig(
        gaze_method=str(args.gaze_method).strip().lower(),
        gaze_dark_percentile=float(args.gaze_dark_percentile),
        gaze_template_radius_ratio=float(args.gaze_template_radius_ratio),
        gaze_dtbge_step_gain=float(args.gaze_dtbge_step_gain),
        gaze_smoothing_alpha=float(args.gaze_smoothing_alpha),
        gaze_calib_frames=int(max(5, args.gaze_calib_frames)),
        gaze_focal_px=float(args.gaze_focal_px),
        gaze_detect_every_n=int(max(1, args.gaze_detect_every_n)),
        gaze_detect_downscale=float(args.gaze_detect_downscale),
        gaze_process_every_n=int(max(1, args.gaze_process_every_n)),
    )
    rppg_cfg = RPPGConfig(
        window_sec=args.window_sec,
        update_sec=args.update_sec,
        min_quality_db=args.min_quality_db,
        hard_quality_gate=bool(args.hard_quality_gate),
        allow_stale_output=not bool(args.disable_stale_output),
        stale_hold_sec=float(max(0.0, args.stale_hold_sec)),
    )
    behavior_cfg = BehaviorConfig(
        update_sec=args.update_sec,
        gaze_on_screen_visual_angle_deg=float(args.gaze_onscreen_angle_deg),
        gaze_min_quality=float(args.gaze_min_quality),
        gaze_window_sec=float(max(2.0, args.gaze_window_sec)),
    )
    policy_cfg = PolicyConfig()
    lifecycle_cfg = LifecycleConfig(start_paused=not bool(args.no_ui))
    user_loop_cfg = UserLoopConfig(
        enable_camera_commands=bool(args.enable_adaptive_camera_control),
        pause_on_eye_prompt_sec=float(max(0.0, args.eye_break_pause_sec)),
    )
    adaptation_cfg = AdaptationConfig()
    monitor_cfg = MonitorConfig()
    diagnostics_cfg = DiagnosticsConfig(
        enabled=bool(args.enable_diagnostics),
        duration_sec=float(args.diag_duration_sec),
        output_dir=args.diag_output_dir,
    )
    export_cfg = ExportConfig(
        enabled=not bool(args.disable_metrics_export),
        output_dir=args.metrics_output_dir,
    )

    registry = ModulePluginRegistry()
    register_default_plugins(registry)

    active_plugins: dict[str, str] = {
        "rppg": args.rppg_plugin.strip().lower(),
        "behavior": args.behavior_plugin.strip().lower(),
    }
    if active_plugins["rppg"] not in registry.available("rppg"):
        active_plugins["rppg"] = "pos"
    if active_plugins["behavior"] not in registry.available("behavior"):
        active_plugins["behavior"] = "default"

    enable_features = workload in {"c2", "c3", "c4"}
    enable_rppg = workload in {"c3", "c4"}
    enable_behavior = workload == "c4"
    enable_policy = workload == "c4"
    enable_translation = workload == "c4"

    shared_timebase = CaptureTimebase()
    static_workers: dict[str, StoppableWorker] = {
        "capture": CaptureService(scheduler, capture_cfg, stats, timebase=shared_timebase),
        "monitor": RuntimeMonitorV2(scheduler, monitor_cfg, stats),
        "lifecycle": LifecycleManagerV2(scheduler, lifecycle_cfg, stats),
    }
    if enable_features:
        static_workers["features"] = FeatureExtractorV2(scheduler, feature_cfg, stats)
    if enable_policy:
        static_workers["policy"] = PolicyControllerV2(scheduler, policy_cfg, stats)
    if enable_translation:
        static_workers["adaptation_engine"] = AdaptationEngineV2(scheduler, adaptation_cfg, stats)
        static_workers["prompt_scheduler"] = PromptSchedulerV2(scheduler, adaptation_cfg, stats)
        static_workers["translation_adapter"] = TranslationAdapterV2(scheduler, adaptation_cfg, stats)
    if workload == "c4":
        static_workers["privacy_policy_manager"] = PrivacyPolicyManagerV2(
            scheduler, diagnostics_cfg, stats
        )
        static_workers["user_behavior_loop"] = UserBehaviorLoopV2(
            scheduler, user_loop_cfg, stats
        )
    if diagnostics_cfg.enabled:
        static_workers["diagnostics"] = DiagnosticsRecorderV2(scheduler, diagnostics_cfg, stats)
    if export_cfg.enabled:
        static_workers["export"] = MetricsExporterV2(scheduler, export_cfg, stats)

    dynamic_workers: dict[str, StoppableWorker] = {}
    if enable_rppg:
        dynamic_workers["rppg"] = registry.create("rppg", active_plugins["rppg"], scheduler, rppg_cfg, stats)
    if enable_behavior:
        dynamic_workers["behavior"] = registry.create(
            "behavior",
            active_plugins["behavior"],
            scheduler,
            behavior_cfg,
            stats,
        )

    ui: DashboardUI | None = None
    if not args.no_ui:
        try:
            ui = DashboardUI(
                initial_plugins=dict(active_plugins),
            )
        except Exception:
            ui = None
    gui_bridge = GuiBridge(scheduler, ui)

    shutting_down = False

    def shutdown_handler(_sig: int, _frame: object) -> None:
        nonlocal shutting_down
        shutting_down = True

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    for w in list(static_workers.values()) + list(dynamic_workers.values()):
        w.start()
    if ui is None and lifecycle_cfg.start_paused:
        # If UI failed to initialize, auto-resume so headless execution still works.
        scheduler.publish(
            "runtime_commands",
            RuntimeCommandMessage(timestamp=time.monotonic(), action="start", source="bootstrap"),
        )

    LOG.info("Running. Press Ctrl+C to stop.")
    LOG.info("UI mode: enabled." if ui is not None else "UI mode: disabled.")
    LOG.info(f"Workload config: {workload.upper()}")
    LOG.info(
        "Landmark extraction: "
        f"MediaPipe FaceMesh {mp.__version__} | OpenCV {cv2.__version__} | Python {sys.version.split()[0]}"
    )
    if diagnostics_cfg.enabled:
        LOG.info(
            f"Diagnostics capture: ENABLED (opt-in) for {diagnostics_cfg.duration_sec:.0f}s "
            f"-> {diagnostics_cfg.output_dir}"
        )
    else:
        LOG.info("Diagnostics capture: disabled (privacy-preserving default).")
    if export_cfg.enabled:
        LOG.info(f"Metrics export: enabled -> {export_cfg.output_dir}")
    else:
        LOG.info("Metrics export: disabled.")
    if user_loop_cfg.enable_camera_commands:
        LOG.info(
            f"Adaptive camera control: enabled (eye-break pause={user_loop_cfg.pause_on_eye_prompt_sec:.1f}s)."
        )
    else:
        LOG.info("Adaptive camera control: disabled (default; no impact on rPPG path).")
    LOG.info(
        "Stream logs: verbose."
        if LOG.isEnabledFor(logging.DEBUG)
        else "Stream logs: compact (use --verbose-stream-logs for per-update prints)."
    )

    try:
        run_start_ts = time.monotonic()
        while not shutting_down:
            if max_runtime_sec > 0.0 and (time.monotonic() - run_start_ts) >= max_runtime_sec:
                shutting_down = True
                continue
            gui_bridge.drain_once()

            if ui is not None:
                for action in ui.consume_runtime_commands():
                    scheduler.publish(
                        "runtime_commands",
                        RuntimeCommandMessage(timestamp=time.monotonic(), action=action),
                    )
                if ui.closed:
                    shutting_down = True
                else:
                    ui.tick()
            time.sleep(0.01)
    finally:
        for w in list(dynamic_workers.values()) + list(static_workers.values()):
            w.stop()
        for w in list(dynamic_workers.values()) + list(static_workers.values()):
            w.join(timeout=2.0)
        LOG.info("Stopped.")
    return 0


def _drain_queue(q: queue.Queue[Any], on_message: Callable[[Any], None]) -> None:
    while True:
        try:
            msg = q.get_nowait()
        except queue.Empty:
            return
        on_message(msg)


def _clear_queue(q: queue.Queue[Any]) -> None:
    _drain_queue(q, lambda _msg: None)


def _pop_latest(q: queue.Queue[Any]) -> Any | None:
    latest: Any | None = None
    while True:
        try:
            latest = q.get_nowait()
        except queue.Empty:
            return latest


def _drain_capture_quality(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_capture_quality)


def _drain_frames(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        # clear queue to avoid buildup when UI is disabled
        _clear_queue(q)
        return
    latest = _pop_latest(q)
    if latest is not None:
        ui.on_frame(latest)


def _drain_controls(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_control)


def _drain_runtime_state(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_runtime_state)


def _drain_worker_health(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_worker_health)


def _drain_rppg(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    def _on_message(msg: RPPGEstimateMessage) -> None:
        if LOG.isEnabledFor(logging.DEBUG):
            if msg.state == "ok" and msg.heart_rate_bpm is not None:
                LOG.debug(f"rPPG | ok | HR={msg.heart_rate_bpm:.1f} bpm | quality={msg.quality_db:.1f} dB")
            else:
                LOG.debug(f"rPPG | no_estimate | reason={msg.reason}")
        if ui is not None:
            ui.on_rppg(msg)

    _drain_queue(q, _on_message)


def _drain_behavior(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    def _on_message(msg: BehaviorEstimateMessage) -> None:
        if LOG.isEnabledFor(logging.DEBUG) and msg.state == "ok":
            gaze_ang = msg.debug.get("gaze_visual_angle_deg") if isinstance(msg.debug, dict) else None
            gaze_acc2 = msg.debug.get("gaze_acc_le_2deg") if isinstance(msg.debug, dict) else None
            gaze_extra = ""
            if gaze_ang is not None and np.isfinite(gaze_ang):
                gaze_extra = f" gaze_angle={float(gaze_ang):.2f}deg"
            if gaze_acc2 is not None and np.isfinite(gaze_acc2):
                gaze_extra += f" acc<=2deg={(100.0*float(gaze_acc2)):.0f}%"
            posture_extra = ""
            if isinstance(msg.debug, dict):
                pr = msg.debug.get("posture_state_reason")
                pp = msg.debug.get("posture_pitch_deg")
                pb = msg.debug.get("posture_baseline_pitch_deg")
                pd = msg.debug.get("posture_median_abs_delta_deg")
                if pr is not None:
                    posture_extra += f" posture_reason={pr}"
                if pp is not None and np.isfinite(pp):
                    posture_extra += f" pitch={float(pp):.1f}"
                if pb is not None and np.isfinite(pb):
                    posture_extra += f" base={float(pb):.1f}"
                if pd is not None and np.isfinite(pd):
                    posture_extra += f" d={float(pd):.1f}"
            LOG.debug(
                "BEHAV | ok | "
                f"posture={msg.posture_state} gaze={((msg.gaze_on_screen_ratio or 0.0)*100):.0f}% "
                f"blink={msg.blink_rate_per_min or 0.0:.0f}/min distance={msg.viewing_distance_cm or 0.0:.0f}cm"
                f"{gaze_extra}{posture_extra}"
            )
        elif LOG.isEnabledFor(logging.DEBUG):
            LOG.debug(f"BEHAV | no_estimate | reason={msg.reason}")
        if ui is not None:
            ui.on_behavior(msg)

    _drain_queue(q, _on_message)


def _drain_feedback(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    def _on_message(msg: FeedbackMessage) -> None:
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug(f"feedback[{msg.category or msg.level}]: {msg.text} | {msg.details}")
        if ui is not None:
            ui.on_feedback(msg)

    _drain_queue(q, _on_message)


def _drain_monitor(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_monitor)


def _drain_privacy(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_privacy_policy)


def _drain_user_state(q: queue.Queue[Any], ui: DashboardUI | None) -> None:
    if ui is None:
        _clear_queue(q)
        return
    _drain_queue(q, ui.on_user_state)


if __name__ == "__main__":
    sys.exit(main())
