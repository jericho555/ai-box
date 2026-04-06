from __future__ import annotations

import argparse
import asyncio
import importlib
import time
import signal
import sys
import tempfile
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

# Ensure sibling packages are importable when script is launched directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _import_symbol(module_name: str, symbol_name: str) -> Any:
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


CameraManager = _import_symbol("cameras.camera_manager", "CameraManager")
ConfigListener = _import_symbol("cloud.config_listener", "ConfigListener")
FirebaseClient = _import_symbol("cloud.firebase_client", "FirebaseClient")
UploadManager = _import_symbol("cloud.upload_manager", "UploadManager")
EventDetector = _import_symbol("core.event_detector", "EventDetector")
EventPolicy = _import_symbol("core.event_detector", "EventPolicy")
EventLevel = _import_symbol("core.event_detector", "EventLevel")
FrameBuffer = _import_symbol("core.frame_buffer", "FrameBuffer")
MultiModelPipeline = _import_symbol("core.multi_model_pipeline", "MultiModelPipeline")
GPUManager = _import_symbol("edge.gpu_manager", "GPUManager")
apply_torch_optimizations = _import_symbol("edge.jetson_optimizations", "apply_torch_optimizations")
set_max_performance = _import_symbol("edge.jetson_optimizations", "set_max_performance")
is_jetson = _import_symbol("edge.jetson_optimizations", "is_jetson")
Metrics = _import_symbol("monitoring.prometheus_metrics", "Metrics")
utc_now = _import_symbol("utils.helpers", "utc_now")
write_mp4 = _import_symbol("utils.helpers", "write_mp4")
configure_logging = _import_symbol("utils.logging", "configure_logging")
get_logger = _import_symbol("utils.logging", "get_logger")

logger = get_logger("aibox.start")


class DryRunValidationError(RuntimeError):
    def __init__(self, failures: list[str]) -> None:
        self.failures = failures
        super().__init__("Dry-run validation failed")

    def __str__(self) -> str:
        return "Dry-run validation failed:\n- " + "\n- ".join(self.failures)


class AiboxRuntime:
    # COCO-style skeleton edges aligned to the sample overlay structure.
    _POSE_SKELETON_EDGES = [
        (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
        (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    ]


    def __init__(
        self,
        device_cfg: Dict[str, Any],
        model_cfg: Dict[str, Any],
        max_frames: int | None = None,
        display: bool = False,
        save_rendered: bool = False,
        rendered_output: str | None = None,
    ) -> None:
        self.frame_buffer = FrameBuffer()
        self.device_cfg = device_cfg
        self.model_cfg = model_cfg
        self.max_frames = max_frames
        self._stop_event = asyncio.Event()
        self._previous_gray: dict[str, np.ndarray] = {}

        # Initialize CameraManager for camera operations
        cameras_cfg = device_cfg.get("cameras", {})
        rtsp_urls = cameras_cfg.get("rtsp_urls", [])
        camera_username = cameras_cfg.get("camera_username", "")
        camera_password = cameras_cfg.get("camera_password", "")
        discovery_interval_seconds = cameras_cfg.get("discovery_interval_seconds", 20)
        self.camera_manager = CameraManager(
            rtsp_urls,
            discovery_interval_seconds=discovery_interval_seconds,
            camera_username=camera_username,
            camera_password=camera_password,
        )

        recording = device_cfg.get("recording", {})
        cameras = device_cfg.get("cameras", {})
        monitoring = device_cfg.get("monitoring", {})
        display_cfg = device_cfg.get("display", {})
        firebase_cfg = device_cfg.get("firebase", {})
        object_cfg = model_cfg.get("object_detector", {})
        action_cfg = model_cfg.get("action_classifier", {})
        behavior_cfg = dict(model_cfg.get("behavior", {}))

        self.device_id = str(device_cfg.get("device_id", "device001"))
        self.output_dir = Path(recording.get("output_dir", "./data/results")).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Use a smoother default for rendered/incident videos.
        self.fps = int(recording.get("fps", 30))
        self.pre_event_seconds = int(recording.get("pre_event_seconds", 5))
        self.post_event_seconds = int(recording.get("post_event_seconds", 5))
        self.incident_clip_min_confidence = float(
            recording.get("incident_clip_min_confidence", float(action_cfg.get("high_risk_threshold", 0.8)))
        )
        self.sustained_incident_frames = int(recording.get("sustained_incident_frames", 10))
        self._sustained_counter = {}  # camera_id -> count of sustained frames
        self.display = bool(display or display_cfg.get("enabled", False))
        self.save_rendered = bool(save_rendered)
        default_rendered = self.output_dir / "rendered_preview.mp4"
        self.rendered_output = Path(rendered_output).resolve() if rendered_output else default_rendered
        self.display_keypoint_conf = float(display_cfg.get("pose_confidence_threshold", 0.25))
        # Initialize GPUManager for device info and usage
        self.gpu = GPUManager()
        self.display_box_thickness = max(1, int(display_cfg.get("box_thickness", 3)))
        self.display_font_scale = float(display_cfg.get("font_scale", 0.45))
        self.display_action_banner = bool(display_cfg.get("show_action_banner", True))
        self.display_focus_single_person = bool(display_cfg.get("focus_single_person", True))
        self.display_font_path = Path(display_cfg.get("font_path", PROJECT_ROOT / "fonts" / "Roboto_Condensed-Bold.ttf"))
        self.display_hud_mode = self._normalize_hud_mode(display_cfg.get("hud_mode", "compact"))
        # Pixel-tuned pose styling to match reference overlays.
        self.display_pose_outer_radius_px = max(1, int(display_cfg.get("pose_outer_radius_px", 8)))
        self.display_pose_inner_radius_px = max(1, int(display_cfg.get("pose_inner_radius_px", 5)))
        self.display_pose_ring_thickness_px = max(1, int(display_cfg.get("pose_ring_thickness_px", 4)))
        self.display_pose_limb_thickness_px = max(1, int(display_cfg.get("pose_limb_thickness_px", 4)))
        self.alert_enabled = bool(device_cfg.get("alert_enabled", True))
        self.active_time_start = str(device_cfg.get("active_time_start", "00:00"))
        self.active_time_end = str(device_cfg.get("active_time_end", "23:59"))
        self.consecutive_frames_threshold = max(1, int(device_cfg.get("consecutive_frames_threshold", 1)))
        self._pending_restart_settings: dict[str, Any] = {}
        self._cloud_config_snapshot: dict[str, Any] = {}
        restart_cfg = dict(device_cfg.get("restart", {}))
        self.auto_restart_on_config_change = self._coerce_bool(restart_cfg.get("auto_on_config_change", True), True)
        self.restart_debounce_seconds = max(1, int(restart_cfg.get("debounce_seconds", 45)))
        self._restart_due_monotonic: float | None = None
        self._restart_scheduled_at_iso: str | None = None
        self._restart_reason_keys: set[str] = set()
        self._restart_triggered = False

        pipeline_cfg = device_cfg.get("pipeline", {})
        self.pipeline = MultiModelPipeline(model_cfg=self.model_cfg, project_root=PROJECT_ROOT, logger=logger, pipeline_cfg=pipeline_cfg)


        # --- Detector initialization fix ---
        # Import Detector dynamically to avoid unresolved reference
        try:
            Detector = _import_symbol("asone.detectors.detector", "Detector")
            detector_cfg = model_cfg.get("object_detector", {})
            model_flag = int(detector_cfg.get("model_flag", 56))  # Default to YOLOv6
            weights = detector_cfg.get("weights", None)
            use_cuda = detector_cfg.get("use_cuda", True)
            self.detector = Detector(model_flag=model_flag, weights=weights, use_cuda=use_cuda)
        except Exception as exc:
            self.detector = None
            logger.error(f"Failed to initialize Detector: {exc}")

        # --- EventDetector initialization ---
        try:
            suspicious_threshold = float(model_cfg.get("action_classifier", {}).get("suspicious_threshold", 0.55))
            high_risk_threshold = float(model_cfg.get("action_classifier", {}).get("high_risk_threshold", 0.8))
            cooldown_seconds = int(model_cfg.get("action_classifier", {}).get("cooldown_seconds", 10))
            suspicious_labels = model_cfg.get("object_detector", {}).get("allowed_labels", [])
            behavior_plugin = model_cfg.get("behavior", {}).get("plugin", "shoplifting")
            behavior_config = model_cfg.get("behavior", {})
            self.event_detector = EventDetector(
                policy=EventPolicy(
                    suspicious_threshold=suspicious_threshold,
                    high_risk_threshold=high_risk_threshold,
                    cooldown_seconds=cooldown_seconds,
                ),
                suspicious_labels=suspicious_labels,
                behavior_plugin=behavior_plugin,
                behavior_config=behavior_config,
            )
        except Exception as exc:
            self.event_detector = None
            logger.error(f"Failed to initialize EventDetector: {exc}")

        self.metrics_host = str(monitoring.get("metrics_host", "0.0.0.0"))
        self.metrics_port = int(monitoring.get("metrics_port", 9108))
        # Initialize Metrics for Prometheus monitoring
        self.metrics = Metrics()
        # Initialize FirebaseClient for cloud integration
        credential_path = firebase_cfg.get("credential_path")
        storage_bucket = firebase_cfg.get("storage_bucket")
        self.firebase = FirebaseClient(firebase_cfg.get("enabled", False), credential_path, storage_bucket, self.device_id)
        # Initialize UploadManager for uploading incident clips and logs
        self.uploader = UploadManager(self.firebase)

        # Initialize ConfigListener for cloud config updates
        self.config_listener = ConfigListener(self.firebase, poll_interval_seconds=5, owner_only=True)

    def stop(self) -> None:
        self._stop_event.set()

    def _restart_state(self) -> str:
        if bool(getattr(self, "_restart_triggered", False)):
            return "triggered"
        if getattr(self, "_restart_due_monotonic", None) is not None:
            return "pending"
        return "idle"

    def _write_runtime_status(self, applied: dict[str, Any], restart_required: dict[str, Any]) -> None:
        if not hasattr(self, "firebase") or not hasattr(self.firebase, "write_settings_runtime_status"):
            return
        status_payload = {
            "applied_keys": sorted(applied.keys()),
            "restart_required_keys": sorted(restart_required.keys()),
            "alert_enabled": bool(getattr(self, "alert_enabled", True)),
            "active_time_start": str(getattr(self, "active_time_start", "00:00")),
            "active_time_end": str(getattr(self, "active_time_end", "23:59")),
            "restart_state": self._restart_state(),
            "restart_pending_keys": sorted(getattr(self, "_restart_reason_keys", set())),
            "restart_scheduled_at": getattr(self, "_restart_scheduled_at_iso", None),
            "updatedAt": utc_now().isoformat(),
        }
        self.firebase.write_settings_runtime_status(status_payload)

    def _schedule_config_restart(self, restart_required: dict[str, Any]) -> None:
        if not restart_required:
            return
        self._restart_reason_keys.update(restart_required.keys())
        due_in = float(getattr(self, "restart_debounce_seconds", 45))
        self._restart_due_monotonic = time.monotonic() + due_in
        self._restart_scheduled_at_iso = utc_now().isoformat()
        logger.warning(
            "Scheduling auto-restart in %.0fs due to config changes: %s",
            due_in,
            ", ".join(sorted(restart_required.keys())),
        )

    def _process_pending_restart(self) -> None:
        due = getattr(self, "_restart_due_monotonic", None)
        if due is None or bool(getattr(self, "_restart_triggered", False)):
            return
        if time.monotonic() < due:
            return
        self._restart_triggered = True
        keys = sorted(self._restart_reason_keys)
        logger.warning("Auto-restart triggered by cloud settings update: %s", ", ".join(keys))
        self._write_runtime_status(applied={}, restart_required={k: True for k in keys})
        self.stop()

    def _validate_dry_run(self, strict: bool = True) -> None:
        failures: list[str] = []
        firebase_cfg = self.device_cfg.get("firebase", {})
        firebase_enabled = bool(firebase_cfg.get("enabled", False))

        if self.fps <= 0:
            failures.append("recording.fps must be > 0")
        if self.pre_event_seconds < 0 or self.post_event_seconds < 0:
            failures.append("recording pre/post event seconds must be non-negative")

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix="aibox_dry_run_", dir=str(self.output_dir), delete=False) as tmp:
                probe = Path(tmp.name)
            probe.unlink(missing_ok=True)
        except Exception as exc:
            failures.append(f"recording.output_dir is not writable: {self.output_dir} ({exc})")

        if firebase_enabled:
            credential_path = str(firebase_cfg.get("credential_path", "")).strip()
            if not credential_path:
                failures.append("firebase.enabled=true but firebase.credential_path is empty")
            elif not Path(credential_path).exists():
                failures.append(f"firebase credential file does not exist: {credential_path}")

            storage_bucket = str(firebase_cfg.get("storage_bucket", "")).strip()
            if not storage_bucket:
                failures.append("firebase.enabled=true but firebase.storage_bucket is empty")

            if not self.firebase.enabled:
                failures.append(
                    "firebase.enabled=true but Firebase client is not active; check firebase-admin install/credentials"
                )

        if not getattr(self.metrics, "_enabled", False):
            failures.append("prometheus-client is unavailable; metrics service cannot start")

        failures.extend(self.pipeline.validate())

        if not failures:
            return

        if strict:
            raise DryRunValidationError(failures)

        for failure in failures:
            logger.warning("Dry-run validation warning: %s", failure)

    async def run_dry_run(self, seconds: float = 2.0, strict: bool = True) -> None:
        self._validate_dry_run(strict=strict)
        device_info = self.gpu.device_info()
        logger.info(
            "Starting ai-box dry-run | device=%s | cuda=%s | jetson=%s | trt=%s | fp16=%s | parallel=%s | duration=%.1fs | strict=%s",
            device_info.name,
            device_info.cuda_available,
            device_info.is_jetson,
            bool(self.model_cfg.get("tensorrt_enabled", False)),
            bool(self.model_cfg.get("use_fp16", True)),
            bool(self.model_cfg.get("parallel_inference", False)),
            seconds,
            strict,
        )
        apply_torch_optimizations(use_fp16=bool(self.model_cfg.get("use_fp16", True)))
        if is_jetson():
            set_max_performance()

        warmup_frames = int(self.model_cfg.get("warmup_frames", 2))
        if warmup_frames > 0 and hasattr(self, "pipeline"):
            self.pipeline.warmup(warmup_frames=warmup_frames)

        self.metrics.serve(host=self.metrics_host, port=self.metrics_port)
        self.uploader.start()
        initial_cfg = self.firebase.fetch_device_config() if hasattr(self, "firebase") else {}
        if initial_cfg:
            self._cloud_config_snapshot = dict(initial_cfg)
            self._on_cloud_config(initial_cfg)
            if hasattr(self.config_listener, "seed_current"):
                self.config_listener.seed_current(initial_cfg)
        self.config_listener.start(self._on_cloud_config)

        # Touch key integrations so deployment checks fail early on bad wiring.
        self.metrics.set_camera_count(self.camera_manager.camera_count())
        self.metrics.set_gpu_usage(self.gpu.gpu_usage_percent())

        end_at = asyncio.get_running_loop().time() + max(0.0, float(seconds))
        try:
            while not self._stop_event.is_set() and asyncio.get_running_loop().time() < end_at:
                self._process_pending_restart()
                await asyncio.sleep(0.1)
            logger.info("Dry-run checks completed")
        finally:
            self.config_listener.stop()
            self.uploader.stop()
            if hasattr(self, "pipeline"):
                self.pipeline.close()
            logger.info("ai-box dry-run stopped")

    def _draw_hud_panel(
        self,
        frame: np.ndarray,
        camera_id: str,
        event_level: str,
        action_score: float,
        person_confidence: float,
        labels: list[str],
        cv_font: int,
        line_aa: int,
        font_scale: float,
        text_thickness: int,
    ) -> None:
        rectangle = getattr(cv2, "rectangle")

        layout = self._hud_layout(font_scale)
        panel_x1, panel_y1, panel_x2, panel_y2 = layout["panel"]
        severity_color = self._event_color(event_level)
        event_text = self._event_display_label(event_level)
        action_text = self._event_display_label(event_level)

        row_y = layout["row_y"]
        row_step = layout["row_step"]
        small_scale = layout["font_scale"]
        rows: list[tuple[str, tuple[int, int, int]]] = [
            (f"Camera: {camera_id}", (235, 235, 235)),
            (f"Status: {event_text}", severity_color),
            (f"Action: {action_score:.3f}    Person: {person_confidence:.3f}", (200, 255, 200)),
            (f"Action: {action_text}", (220, 220, 220)),
        ]

        for idx, (text, color) in enumerate(rows):
            # Use the same TTF renderer as person banners for visual consistency.
            self._draw_text_with_font(
                frame=frame,
                text=text,
                position=(panel_x1 + 10, row_y + row_step * idx - 16),
                color=color,
                cv_font=cv_font,
                font_scale=small_scale,
                thickness=text_thickness,
                line_aa=line_aa,
            )

    @staticmethod
    def _coerce_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return default
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _parse_clock(value: str) -> tuple[int, int] | None:
        try:
            parsed = datetime.strptime(str(value).strip(), "%H:%M")
            return parsed.hour, parsed.minute
        except Exception:
            return None

    def _is_active_time(self, timestamp: float) -> bool:
        start = self._parse_clock(getattr(self, "active_time_start", "00:00"))
        end = self._parse_clock(getattr(self, "active_time_end", "23:59"))
        if start is None or end is None:
            return True

        current = datetime.fromtimestamp(float(timestamp))
        current_minutes = current.hour * 60 + current.minute
        start_minutes = start[0] * 60 + start[1]
        end_minutes = end[0] * 60 + end[1]

        if start_minutes == end_minutes:
            return True
        if start_minutes < end_minutes:
            return start_minutes <= current_minutes <= end_minutes
        return current_minutes >= start_minutes or current_minutes <= end_minutes

    def _alerts_enabled_at(self, timestamp: float) -> bool:
        return bool(getattr(self, "alert_enabled", True)) and self._is_active_time(timestamp)

    def _apply_display_runtime_config(self, cfg: Dict[str, Any]) -> dict[str, Any]:
        applied: dict[str, Any] = {}
        numeric_fields = {
            "box_thickness": ("display_box_thickness", int, lambda v: max(1, int(v))),
            "font_scale": ("display_font_scale", float, float),
            "pose_confidence_threshold": ("display_keypoint_conf", float, float),
            "pose_outer_radius_px": ("display_pose_outer_radius_px", int, lambda v: max(1, int(v))),
            "pose_inner_radius_px": ("display_pose_inner_radius_px", int, lambda v: max(1, int(v))),
            "pose_ring_thickness_px": ("display_pose_ring_thickness_px", int, lambda v: max(1, int(v))),
            "pose_limb_thickness_px": ("display_pose_limb_thickness_px", int, lambda v: max(1, int(v))),
        }
        for key, (attr_name, _cast, normalizer) in numeric_fields.items():
            if key not in cfg:
                continue
            try:
                value = normalizer(cfg[key])
            except (TypeError, ValueError):
                continue
            setattr(self, attr_name, value)
            applied[key] = value

        bool_fields = {
            "show_action_banner": "display_action_banner",
            "focus_single_person": "display_focus_single_person",
        }
        for key, attr_name in bool_fields.items():
            if key not in cfg:
                continue
            value = self._coerce_bool(cfg[key], default=bool(getattr(self, attr_name, False)))
            setattr(self, attr_name, value)
            applied[key] = value

        if "hud_mode" in cfg:
            value = self._normalize_hud_mode(cfg["hud_mode"])
            self.display_hud_mode = value
            applied["hud_mode"] = value

        return applied

    def _on_cloud_config(self, cfg: Dict[str, Any]) -> None:
        previous_cfg = dict(getattr(self, "_cloud_config_snapshot", {}))
        self._cloud_config_snapshot = dict(cfg)
        applied: dict[str, Any] = {}
        policy_patch: dict[str, Any] = {}
        behavior_patch: dict[str, Any] = {}

        if "alert_sensitivity" in cfg:
            try:
                suspicious_threshold = max(0.0, min(1.0, float(cfg["alert_sensitivity"])))
                policy_patch["suspicious_threshold"] = suspicious_threshold
                current_high = float(getattr(self.pipeline, "fusion_alert_threshold", 0.8))
                policy_patch["fusion_alert_threshold"] = max(current_high, min(1.0, suspicious_threshold + 0.15))
            except (TypeError, ValueError):
                logger.warning("Ignoring invalid remote alert_sensitivity=%r", cfg.get("alert_sensitivity"))

        if "alert_cooldown_seconds" in cfg:
            try:
                policy_patch["cooldown_seconds"] = max(0, int(cfg["alert_cooldown_seconds"]))
            except (TypeError, ValueError):
                logger.warning("Ignoring invalid remote alert_cooldown_seconds=%r", cfg.get("alert_cooldown_seconds"))

        fallback_key_map = {
            "allow_action_only_escalation": "allow_action_only_escalation",
            "action_only_fallback_enabled": "allow_action_only_escalation",
            "action_only_threshold": "action_only_threshold",
            "action_only_fallback_threshold": "action_only_threshold",
            "action_only_min_hits": "action_only_min_hits",
            "action_only_fallback_min_hits": "action_only_min_hits",
        }
        for key, canonical_key in fallback_key_map.items():
            if key in cfg:
                behavior_patch[canonical_key] = cfg[key]

        try:
            if policy_patch:
                applied.update(self.pipeline.apply_runtime_config(policy_patch))
        except Exception as exc:
            logger.warning("Ignoring invalid remote config update: %s", exc)

        if behavior_patch and hasattr(self.detector, "update_behavior_config"):
            try:
                applied.update(self.detector.update_behavior_config(behavior_patch))
            except Exception as exc:
                logger.warning("Ignoring invalid remote behavior config update: %s", exc)

        if "alert_enabled" in cfg:
            self.alert_enabled = self._coerce_bool(cfg["alert_enabled"], default=self.alert_enabled)
            applied["alert_enabled"] = self.alert_enabled
        if "active_time_start" in cfg:
            self.active_time_start = str(cfg["active_time_start"])
            applied["active_time_start"] = self.active_time_start
        if "active_time_end" in cfg:
            self.active_time_end = str(cfg["active_time_end"])
            applied["active_time_end"] = self.active_time_end
        if "consecutive_frames_threshold" in cfg:
            try:
                self.consecutive_frames_threshold = max(1, int(cfg["consecutive_frames_threshold"]))
                applied["consecutive_frames_threshold"] = self.consecutive_frames_threshold
            except (TypeError, ValueError):
                logger.warning(
                    "Ignoring invalid remote consecutive_frames_threshold=%r",
                    cfg.get("consecutive_frames_threshold"),
                )

        if "camera_username" in cfg or "camera_password" in cfg:
            manager = getattr(self, "camera_manager", None)
            camera_username = str(cfg.get("camera_username", getattr(manager, "_camera_username", "")))
            camera_password = str(cfg.get("camera_password", getattr(manager, "_camera_password", "")))
            if manager is not None and hasattr(manager, "set_credentials"):
                manager.set_credentials(camera_username=camera_username, camera_password=camera_password)

        if hasattr(self, "pipeline") and hasattr(self.pipeline, "apply_runtime_config"):
            try:
                applied.update(self.pipeline.apply_runtime_config(cfg))
            except Exception as exc:
                logger.warning("Failed to apply remote pipeline config: %s", exc)

        applied.update(self._apply_display_runtime_config(cfg))

        restart_required = {
            key: cfg[key]
            for key in ("camera_count", "camera_username", "camera_password")
            if key in cfg and previous_cfg.get(key) != cfg.get(key)
        }
        if restart_required:
            self._pending_restart_settings.update(restart_required)
            logger.info(
                "Remote settings recorded but require camera restart to fully apply: %s",
                ", ".join(sorted(restart_required)),
            )
            if getattr(self, "auto_restart_on_config_change", True):
                self._schedule_config_restart(restart_required)

        if applied:
            logger.info("Applied remote device settings: %s", ", ".join(sorted(applied)))
        self._write_runtime_status(applied=applied, restart_required=restart_required)

    async def run(self) -> None:
        display_enabled = bool(getattr(self, "display", False))
        save_rendered = bool(getattr(self, "save_rendered", False))
        device_info = self.gpu.device_info()
        logger.info("Starting ai-box runtime | device=%s | cuda=%s", device_info.name, device_info.cuda_available)
        apply_torch_optimizations(use_fp16=bool(self.model_cfg.get("use_fp16", True)))
        if is_jetson():
            set_max_performance()

        warmup_frames = int(self.model_cfg.get("warmup_frames", 2))
        if warmup_frames > 0 and hasattr(self, "pipeline"):
            self.pipeline.warmup(warmup_frames=warmup_frames)

        self.metrics.serve(host=self.metrics_host, port=self.metrics_port)
        self.uploader.start()
        initial_cfg = self.firebase.fetch_device_config() if hasattr(self, "firebase") else {}
        if initial_cfg:
            # Seed snapshot to avoid treating bootstrap values as restart-triggering changes.
            self._cloud_config_snapshot = dict(initial_cfg)
            self._on_cloud_config(initial_cfg)
            if hasattr(self.config_listener, "seed_current"):
                self.config_listener.seed_current(initial_cfg)
        self.camera_manager.start()
        self.config_listener.start(self._on_cloud_config)

        discovery_task = asyncio.create_task(self.camera_manager.discover_new_cameras())
        frame_count = 0
        rendered_writer: Any = None

        try:
            async for frame_item in self.camera_manager.frames():
                if self._stop_event.is_set():
                    break

                self._process_pending_restart()
                if self._stop_event.is_set():
                    break

                frame = frame_item.frame
                camera_id = frame_item.camera_id
                ts = frame_item.ts
                self.frame_buffer.push(camera_id, frame, ts)

                event = None
                if hasattr(self, "pipeline"):
                    result = self.pipeline.infer(camera_id=camera_id, frame=frame)
                    action_score, person_confidence, labels = (
                        result.action_score,
                        result.person_confidence,
                        result.object_labels,
                    )
                    track_key = getattr(result, "track_key", f"{camera_id}:global")

                    # --- New fusion/early-exit logic ---
                    fusion_score, suspicious_count, window_len = self.pipeline.get_fusion_state(track_key)
                    is_suspicious = (
                        window_len >= self.pipeline.fusion_window_size and
                        fusion_score > self.pipeline.fusion_alert_threshold and
                        suspicious_count >= self.pipeline.fusion_min_suspicious_frames
                    )
                    is_normal = (window_len >= self.pipeline.early_exit_normal_frames and fusion_score < self.pipeline.fusion_alert_threshold)
                    normal_count = self.pipeline.update_normal_counter(track_key, is_normal)
                    skip_track = self.pipeline.should_skip_track(track_key)

                    if skip_track and not is_suspicious:
                        # Early exit: skip further alerting for this track
                        continue
                    if is_suspicious:
                        self.pipeline.reset_normal_counter(track_key)
                        if self._alerts_enabled_at(ts):
                            event = self.event_detector.detect(
                                camera_id=camera_id,
                                timestamp=ts,
                                action_score=fusion_score,
                                object_labels=labels,
                                person_confidence=person_confidence,
                            )
                else:
                    result = None
                    action_score, person_confidence, labels = self._score_frame(camera_id, frame)

                # --- Incident logging and rendering (unchanged) ---
                if event is not None:
                    self.metrics.inc_incident(level=event.level.value)
                    incident_doc_id = self.firebase.log_event(event)
                    if self._should_persist_incident_clip(event):
                        clip_path = self._write_incident_clip(camera_id=camera_id, event_ts=ts, frame_shape=frame.shape)
                        if clip_path is not None:
                            self.uploader.enqueue(str(clip_path), incident_doc_id=incident_doc_id)
                    logger.warning(
                        "Incident detected | camera=%s level=%s score=%.3f reason=%s",
                        camera_id,
                        event.level.value,
                        event.score,
                        event.reason,
                    )

                if display_enabled or save_rendered:
                    rendered_frame = self._show_display_frame(
                        camera_id=camera_id,
                        frame=frame,
                        action_score=action_score,
                        person_confidence=person_confidence,
                        labels=labels,
                        event_level=event.level.value if event is not None else "NORMAL",
                        pipeline_result=result,
                        show=display_enabled,
                    )
                    if save_rendered:
                        if rendered_writer is None:
                            self.rendered_output.parent.mkdir(parents=True, exist_ok=True)
                            h, w = rendered_frame.shape[:2]
                            fourcc = getattr(cv2, "VideoWriter_fourcc")
                            writer_ctor = getattr(cv2, "VideoWriter")
                            rendered_writer = writer_ctor(
                                str(self.rendered_output),
                                fourcc(*"mp4v"),
                                float(self.fps),
                                (int(w), int(h)),
                            )
                            if not rendered_writer.isOpened():
                                raise RuntimeError(f"Unable to open rendered output writer: {self.rendered_output}")
                        rendered_writer.write(rendered_frame)

                if display_enabled:
                    wait_key = getattr(cv2, "waitKey")
                    if (wait_key(1) & 0xFF) == ord("q"):
                        logger.info("Display quit requested from keyboard")
                        self.stop()
                        break

                frame_count += 1
                if self.max_frames is not None and frame_count >= self.max_frames:
                    logger.info("Reached max-frames=%d, stopping runtime", self.max_frames)
                    break
        finally:
            discovery_task.cancel()
            with suppress(asyncio.CancelledError):
                await discovery_task
            self.config_listener.stop()
            self.camera_manager.stop()
            self.uploader.stop()
            if hasattr(self, "pipeline"):
                self.pipeline.close()
            if rendered_writer is not None:
                rendered_writer.release()
                logger.info("Saved rendered output to %s", self.rendered_output)
            if display_enabled:
                destroy_windows = getattr(cv2, "destroyAllWindows")
                destroy_windows()
            logger.info("ai-box runtime stopped")

    def _show_display_frame(
        self,
        camera_id: str,
        frame: np.ndarray,
        action_score: float,
        person_confidence: float,
        labels: list[str],
        event_level: str,
        pipeline_result: Any = None,
        show: bool = True,
    ) -> np.ndarray:
        draw = frame.copy()
        put_text = getattr(cv2, "putText")
        rectangle = getattr(cv2, "rectangle")
        line = getattr(cv2, "line")
        imshow = getattr(cv2, "imshow")
        font = getattr(cv2, "FONT_HERSHEY_SIMPLEX")
        line_aa = getattr(cv2, "LINE_AA")
        keypoint_conf = float(getattr(self, "display_keypoint_conf", 0.25))
        box_thickness = int(getattr(self, "display_box_thickness", 3))
        font_scale = float(getattr(self, "display_font_scale", 0.6))
        show_action_banner = bool(getattr(self, "display_action_banner", True))
        focus_single_person = bool(getattr(self, "display_focus_single_person", True))
        text_thickness = max(1, box_thickness)
        joint_ring_thickness = int(getattr(self, "display_pose_ring_thickness_px", 4))
        skeleton_thickness = int(getattr(self, "display_pose_limb_thickness_px", 4))
        outer_joint_radius = int(getattr(self, "display_pose_outer_radius_px", 10))
        inner_joint_radius = int(getattr(self, "display_pose_inner_radius_px", 6))
        severity_color = self._event_color(event_level)

        if pipeline_result is not None:
            person_detections = list(getattr(pipeline_result, "person_detections", []))
            if focus_single_person and person_detections:
                person_detections = [max(person_detections, key=lambda det: float(det.confidence))]

            for person in person_detections:
                x1, y1, x2, y2 = [int(v) for v in person.bbox]
                self._draw_corner_box(draw, x1, y1, x2, y2, color=severity_color, thickness=box_thickness)

                banner_label = self._event_display_label(event_level)
                if show_action_banner:
                    banner_text = f"person: {banner_label}"
                    self._draw_person_banner(draw, x1, y1, banner_text, font, line_aa, severity_color)

            for obj in getattr(pipeline_result, "object_detections", []):
                x1, y1, x2, y2 = [int(v) for v in obj.bbox]
                color = (0, 0, 255) if obj.suspicious else self._label_color(str(obj.label))
                rectangle(draw, (x1, y1), (x2, y2), color, max(1, box_thickness - 1))
                put_text(
                    draw,
                    f"{obj.label} {obj.confidence:.2f}",
                    (x1, max(18, y1 - 6)),
                    font,
                    max(0.45, font_scale - 0.05),
                    color,
                    text_thickness,
                    line_aa,
                )

            for pose in getattr(pipeline_result, "pose_keypoints", []):
                for idx, point in enumerate(pose):
                    x, y, conf = point
                    if conf < keypoint_conf:
                        continue
                    center = (int(x), int(y))
                    self._draw_joint_ring(
                        frame=draw,
                        center=center,
                        outer_radius=outer_joint_radius,
                        inner_radius=inner_joint_radius,
                        color=(255, 255, 255),
                        thickness=joint_ring_thickness,
                    )
                for a, b in self._POSE_SKELETON_EDGES:
                    if a >= len(pose) or b >= len(pose):
                        continue
                    ax, ay, ac = pose[a]
                    bx, by, bc = pose[b]
                    if ac < keypoint_conf or bc < keypoint_conf:
                        continue
                    line(draw, (int(ax), int(ay)), (int(bx), int(by)), (255, 255, 255), skeleton_thickness)

        self._draw_hud_panel(
            frame=draw,
            camera_id=camera_id,
            event_level=event_level,
            action_score=action_score,
            person_confidence=person_confidence,
            labels=labels,
            cv_font=font,
            line_aa=line_aa,
            font_scale=font_scale,
            text_thickness=text_thickness,
        )
        if show:
            imshow(f"ai-box | {camera_id}", draw)
        return draw

    def _draw_corner_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        line = getattr(cv2, "line")
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        corner = max(12, min(w, h) // 5)

        # Top-left
        line(frame, (x1, y1), (x1 + corner, y1), color, thickness)
        line(frame, (x1, y1), (x1, y1 + corner), color, thickness)
        # Top-right
        line(frame, (x2, y1), (x2 - corner, y1), color, thickness)
        line(frame, (x2, y1), (x2, y1 + corner), color, thickness)
        # Bottom-left
        line(frame, (x1, y2), (x1 + corner, y2), color, thickness)
        line(frame, (x1, y2), (x1, y2 - corner), color, thickness)
        # Bottom-right
        line(frame, (x2, y2), (x2 - corner, y2), color, thickness)
        line(frame, (x2, y2), (x2, y2 - corner), color, thickness)

    def _draw_person_banner(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        text: str,
        font: int,
        line_aa: int,
        color: tuple[int, int, int],
    ) -> None:
        rectangle = getattr(cv2, "rectangle")
        get_text_size = getattr(cv2, "getTextSize")

        font_scale = max(0.5, float(getattr(self, "display_font_scale", 0.55)))
        thickness = max(1, int(getattr(self, "display_box_thickness", 2)))

        (tw, th), baseline = get_text_size(text, font, font_scale, thickness)
        bx1 = max(4, x1)
        by2 = max(th + 8, y1 - 6)
        by1 = max(4, by2 - th - baseline - 10)
        bx2 = bx1 + tw + 12

        rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
        self._draw_text_with_font(frame, text, (bx1 + 6, by1 + 2), (255, 255, 255), font, font_scale, thickness, line_aa)

    def _draw_joint_ring(
        self,
        frame: np.ndarray,
        center: tuple[int, int],
        outer_radius: int,
        inner_radius: int,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        circle = getattr(cv2, "circle")

        cx, cy = center
        circle(frame, center, outer_radius, color, thickness)

        if inner_radius <= 0:
            return
        # Inner circle is intentionally smaller than the outer ring to match the sample style.
        circle(frame, center, inner_radius, color, -1)

    def _draw_text_with_font(
        self,
        frame: np.ndarray,
        text: str,
        position: tuple[int, int],
        color: tuple[int, int, int],
        cv_font: int,
        font_scale: float,
        thickness: int,
        line_aa: int,
    ) -> None:
        font = self._load_display_font(size=max(12, int(16 * font_scale)))
        if font is None:
            put_text = getattr(cv2, "putText")
            x, y = position
            put_text(frame, text, (x, y + 20), cv_font, font_scale, color, thickness, line_aa)
            return

        pil_image = Image.fromarray(frame[:, :, ::-1].copy())
        draw = ImageDraw.Draw(pil_image)
        draw.text(position, text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
        frame[:, :] = np.asarray(pil_image)[:, :, ::-1]

    def _load_display_font(self, size: int) -> ImageFont.FreeTypeFont | None:
        try:
            font_path = Path(getattr(self, "display_font_path", PROJECT_ROOT / "fonts" / "Roboto_Condensed-Bold.ttf"))
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            return None

    @staticmethod
    def _normalize_hud_mode(mode: Any) -> str:
        value = str(mode).strip().lower()
        if value in {"compact", "broadcast", "minimal"}:
            return value
        return "compact"

    def _hud_layout(self, font_scale: float) -> dict[str, Any]:
        mode = self._normalize_hud_mode(getattr(self, "display_hud_mode", "compact"))
        if mode == "broadcast":
            return {
                "panel": (8, 8, 470, 154),
                "row_y": 28,
                "row_step": 26,
                "font_scale": max(0.40, font_scale - 0.05),
                "show_objects": False,
            }
        if mode == "minimal":
            return {
                "panel": (8, 8, 350, 98),
                "row_y": 28,
                "row_step": 24,
                "font_scale": max(0.32, font_scale - 0.15),
                "show_objects": False,
            }
        return {
            "panel": (8, 8, 390, 126),
            "row_y": 30,
            "row_step": 22,
            "font_scale": max(0.32, font_scale - 0.18),
            "show_objects": False,
        }

    @staticmethod
    def _event_display_label(event_level: str) -> str:
        level = str(event_level).upper()
        if level == "HIGH_RISK":
            return "High Risk"
        if level == "SUSPICIOUS":
            return "Suspicious"
        return "Normal"

    @staticmethod
    def _event_color(event_level: str) -> tuple[int, int, int]:
        level = str(event_level).upper()
        if level == "HIGH_RISK":
            return (0, 0, 255)
        if level == "SUSPICIOUS":
            return (0, 191, 255)
        return (0, 200, 0)

    @staticmethod
    def _label_color(label: str) -> tuple[int, int, int]:
        palette = [
            (255, 180, 0),
            (0, 200, 255),
            (180, 255, 0),
            (255, 120, 180),
            (120, 220, 255),
            (255, 255, 120),
        ]
        idx = abs(hash(label)) % len(palette)
        return palette[idx]

    def _score_frame(self, camera_id: str, frame: np.ndarray) -> tuple[float, float, list[str]]:
        # noinspection PyUnresolvedReferences
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev = self._previous_gray.get(camera_id)
        self._previous_gray[camera_id] = gray

        if prev is None:
            return 0.0, 0.0, []

        # noinspection PyUnresolvedReferences
        diff = cv2.absdiff(prev, gray)
        motion = float(np.mean(diff) / 255.0)

        # Heuristic-only scoring until ML inference modules are wired in.
        action_score = motion
        person_confidence = min(1.0, 0.5 + motion)
        labels: list[str] = ["suspicious"] if motion >= 0.75 else []
        return action_score, person_confidence, labels

    def _write_incident_clip(self, camera_id: str, event_ts: float, frame_shape: tuple[int, int, int]) -> Path | None:
        start_ts = event_ts - float(self.pre_event_seconds)
        end_ts = event_ts + float(self.post_event_seconds)
        frames = self.frame_buffer.get_window(camera_id, start_ts=start_ts, end_ts=end_ts)

        timestamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
        clip_path = self.output_dir / f"incident_{camera_id}_{timestamp}.mp4"
        height, width = int(frame_shape[0]), int(frame_shape[1])

        if not frames:
            # Skip writing invalid/empty files that media players cannot open.
            logger.warning("Skipping incident clip write: no buffered frames for camera=%s", camera_id)
            return None

        write_mp4(frames, str(clip_path), fps=self.fps, frame_size=(width, height))

        return clip_path

    def _should_persist_incident_clip(self, event: Any) -> bool:
        level = getattr(event, "level", None)
        if level != EventLevel.HIGH_RISK:
            return False
        score = float(getattr(event, "score", 0.0))
        return score >= float(getattr(self, "incident_clip_min_confidence", 0.8))


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return loaded


def _resolve_paths(base: Path, device_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(device_cfg)

    def _resolve_candidate(value: str, prefer_project_root: bool = False) -> str:
        candidate = Path(value)
        if candidate.is_absolute():
            return str(candidate)
        project_resolved = (PROJECT_ROOT / candidate).resolve()
        if prefer_project_root:
            return str(project_resolved)
        base_resolved = (base / candidate).resolve()
        if base_resolved.exists():
            return str(base_resolved)
        return str(project_resolved)

    firebase_cfg = dict(cfg.get("firebase", {}))
    credential_path = firebase_cfg.get("credential_path")
    if isinstance(credential_path, str) and credential_path:
        firebase_cfg["credential_path"] = _resolve_candidate(credential_path, prefer_project_root=True)
    cfg["firebase"] = firebase_cfg

    recording_cfg = dict(cfg.get("recording", {}))
    output_dir = recording_cfg.get("output_dir")
    if isinstance(output_dir, str) and output_dir:
        recording_cfg["output_dir"] = _resolve_candidate(output_dir, prefer_project_root=True)
    cfg["recording"] = recording_cfg
    return cfg


def _apply_sample_video_override(device_cfg: Dict[str, Any], sample_video: str | None) -> Dict[str, Any]:
    if not sample_video:
        return device_cfg

    sample_path = Path(sample_video).resolve()
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample video not found: {sample_path}")

    cfg = dict(device_cfg)
    cameras_cfg = dict(cfg.get("cameras", {}))
    cameras_cfg["rtsp_urls"] = [str(sample_path)]
    cfg["cameras"] = cameras_cfg
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start AI Box runtime")
    parser.add_argument("--device-config", default="configs/device_config.yaml", help="Path to device YAML config")
    parser.add_argument("--model-config", default="configs/model_config.yaml", help="Path to model YAML config")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap for frames processed before exit")
    parser.add_argument("--display", action="store_true", help="Render annotated frames in a local display window")
    parser.add_argument("--save-rendered", action="store_true", help="Save rendered annotated video output to disk")
    parser.add_argument("--rendered-output", default=None, help="Path to rendered output MP4 file")
    parser.add_argument("--sample-video", default=None, help="Path to local sample video to use instead of RTSP URLs")
    parser.add_argument("--dry-run", action="store_true", help="Validate config/service wiring without camera ingestion")
    parser.add_argument(
        "--dry-run-seconds",
        type=float,
        default=2.0,
        help="How long dry-run should keep background services active before exit",
    )
    parser.set_defaults(strict=True)
    parser.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        help="Fail dry-run on validation issues (default)",
    )
    parser.add_argument(
        "--no-strict",
        dest="strict",
        action="store_false",
        help="Log dry-run validation issues as warnings and continue",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device_cfg_path = Path(args.device_config).resolve()
    model_cfg_path = Path(args.model_config).resolve()

    device_cfg = _resolve_paths(device_cfg_path.parent, _load_yaml(device_cfg_path))
    device_cfg = _apply_sample_video_override(device_cfg, args.sample_video)
    model_cfg = _load_yaml(model_cfg_path)

    configure_logging(str(device_cfg.get("log_level", "INFO")))

    runtime = AiboxRuntime(
        device_cfg=device_cfg,
        model_cfg=model_cfg,
        max_frames=args.max_frames,
        display=bool(args.display),
        save_rendered=bool(args.save_rendered),
        rendered_output=args.rendered_output,
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Signal %s received, shutting down", signum)
        runtime.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    exit_code = 0
    try:
        if args.dry_run:
            loop.run_until_complete(runtime.run_dry_run(seconds=args.dry_run_seconds, strict=bool(args.strict)))
        else:
            loop.run_until_complete(runtime.run())
    except DryRunValidationError as exc:
        logger.error(str(exc))
        exit_code = 2
    except Exception as exc:
        logger.exception("Runtime failed: %s", exc)
        exit_code = 1
    finally:
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

