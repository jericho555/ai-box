from __future__ import annotations

import asyncio
import argparse
import datetime
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

# Keep imports stable when tests are run directly from different working directories.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

_SPEC = importlib.util.spec_from_file_location("start_ai_box", PROJECT_ROOT / "scripts" / "start_ai_box.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Unable to load start_ai_box module for tests")
start_ai_box = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(start_ai_box)


class _DeviceInfo:
    name = "cpu"
    cuda_available = False


class _GPUStub:
    def device_info(self) -> _DeviceInfo:
        return _DeviceInfo()


class _MetricsStub:
    def serve(self, host: str, port: int) -> None:
        return None


class _StartStopStub:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self, *_args, **_kwargs) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class _CameraManagerStub(_StartStopStub):
    def camera_count(self) -> int:
        return 0

    async def discover_new_cameras(self) -> None:
        while True:
            await asyncio.sleep(1)

    async def frames(self):
        for _ in ():
            yield _


class _PipelineConfigStub:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_runtime_config(self, cfg: dict) -> dict:
        self.calls.append(dict(cfg))
        return {"confidence_threshold": cfg.get("confidence_threshold")}


class TestAiboxRuntime(unittest.IsolatedAsyncioTestCase):
    async def test_run_cleanup_cancels_discovery_task_without_name_error(self) -> None:
        runtime = start_ai_box.AiboxRuntime.__new__(start_ai_box.AiboxRuntime)
        runtime.gpu = _GPUStub()
        runtime.model_cfg = {}
        runtime.metrics_host = "127.0.0.1"
        runtime.metrics_port = 9108
        runtime.metrics = _MetricsStub()
        runtime.uploader = _StartStopStub()
        runtime.camera_manager = _CameraManagerStub()
        runtime.config_listener = _StartStopStub()
        runtime._stop_event = asyncio.Event()
        runtime.max_frames = None

        with patch.object(start_ai_box, "apply_torch_optimizations", lambda use_fp16: None):
            await runtime.run()

        self.assertTrue(runtime.config_listener.started)
        self.assertTrue(runtime.config_listener.stopped)
        self.assertTrue(runtime.camera_manager.started)
        self.assertTrue(runtime.camera_manager.stopped)
        self.assertTrue(runtime.uploader.started)
        self.assertTrue(runtime.uploader.stopped)

    async def test_show_display_frame_draws_skeleton_lines_thicker_than_joint_rings(self) -> None:
        runtime = start_ai_box.AiboxRuntime.__new__(start_ai_box.AiboxRuntime)
        runtime.display_keypoint_conf = 0.25
        runtime.display_box_thickness = 2
        runtime.display_font_scale = 0.55
        runtime.display_action_banner = True
        runtime.display_focus_single_person = True
        runtime.display_font_path = PROJECT_ROOT / "fonts" / "Roboto_Condensed-Bold.ttf"
        runtime.display_pose_outer_radius_px = 10
        runtime.display_pose_inner_radius_px = 6
        runtime.display_pose_ring_thickness_px = 4
        runtime.display_pose_limb_thickness_px = 4

        circle_mock = Mock()
        line_mock = Mock()
        cv2_stub = SimpleNamespace(
            putText=Mock(),
            rectangle=Mock(),
            circle=circle_mock,
            line=line_mock,
            imshow=Mock(),
            getTextSize=Mock(return_value=((120, 18), 4)),
            FONT_HERSHEY_SIMPLEX=0,
            LINE_AA=16,
        )
        pipeline_result = SimpleNamespace(
            person_detections=[SimpleNamespace(bbox=(10, 10, 80, 120), confidence=0.9)],
            object_detections=[],
            pose_keypoints=[[(20.0, 20.0, 1.0), (30.0, 40.0, 1.0)]],
            action_label="Suspicious",
        )
        frame = np.zeros((160, 120, 3), dtype=np.uint8)

        with patch.object(start_ai_box, "cv2", cv2_stub):
            runtime._show_display_frame(
                camera_id="cam-1",
                frame=frame,
                action_score=0.8,
                person_confidence=0.9,
                labels=["suspicious"],
                event_level="HIGH_RISK",
                pipeline_result=pipeline_result,
            )

        outer_radius = circle_mock.call_args_list[0].args[2]
        joint_ring_thickness = circle_mock.call_args_list[0].args[4]
        inner_radius = circle_mock.call_args_list[1].args[2]
        inner_fill = circle_mock.call_args_list[1].args[4]
        skeleton_line_thickness = line_mock.call_args_list[-1].args[4]

        self.assertEqual(outer_radius, 10)
        self.assertEqual(inner_radius, 6)
        self.assertEqual(joint_ring_thickness, 4)
        self.assertEqual(skeleton_line_thickness, 4)
        self.assertEqual(inner_fill, -1)

    def test_event_display_label_humanizes_levels(self) -> None:
        self.assertEqual(start_ai_box.AiboxRuntime._event_display_label("NORMAL"), "Normal")
        self.assertEqual(start_ai_box.AiboxRuntime._event_display_label("SUSPICIOUS"), "Suspicious")
        self.assertEqual(start_ai_box.AiboxRuntime._event_display_label("HIGH_RISK"), "High Risk")

    def test_hud_mode_normalization_defaults_to_compact(self) -> None:
        self.assertEqual(start_ai_box.AiboxRuntime._normalize_hud_mode("compact"), "compact")
        self.assertEqual(start_ai_box.AiboxRuntime._normalize_hud_mode("broadcast"), "broadcast")
        self.assertEqual(start_ai_box.AiboxRuntime._normalize_hud_mode("minimal"), "minimal")
        self.assertEqual(start_ai_box.AiboxRuntime._normalize_hud_mode("unknown"), "compact")

    def test_hud_panel_uses_shared_ttf_text_renderer(self) -> None:
        runtime = start_ai_box.AiboxRuntime.__new__(start_ai_box.AiboxRuntime)
        runtime.display_hud_mode = "compact"
        runtime._draw_text_with_font = Mock()

        cv2_stub = SimpleNamespace(
            rectangle=Mock(),
            putText=Mock(),
        )
        frame = np.zeros((180, 320, 3), dtype=np.uint8)

        with patch.object(start_ai_box, "cv2", cv2_stub):
            runtime._draw_hud_panel(
                frame=frame,
                camera_id="cam-1",
                event_level="SUSPICIOUS",
                action_score=0.731,
                person_confidence=0.894,
                labels=["suspicious", "bag"],
                cv_font=0,
                line_aa=16,
                font_scale=0.55,
                text_thickness=2,
            )

        self.assertEqual(runtime._draw_text_with_font.call_count, 4)
        cv2_stub.putText.assert_not_called()

    def test_on_cloud_config_applies_remote_settings_to_runtime_and_pipeline(self) -> None:
        runtime = start_ai_box.AiboxRuntime.__new__(start_ai_box.AiboxRuntime)
        runtime.alert_enabled = True
        runtime.active_time_start = "00:00"
        runtime.active_time_end = "23:59"
        runtime.consecutive_frames_threshold = 1
        runtime.display_box_thickness = 2
        runtime.display_font_scale = 0.55
        runtime.display_keypoint_conf = 0.25
        runtime.display_pose_outer_radius_px = 10
        runtime.display_pose_inner_radius_px = 6
        runtime.display_pose_ring_thickness_px = 4
        runtime.display_pose_limb_thickness_px = 4
        runtime.display_action_banner = True
        runtime.display_focus_single_person = True
        runtime.display_hud_mode = "compact"
        runtime.auto_restart_on_config_change = True
        runtime.restart_debounce_seconds = 30
        runtime._restart_due_monotonic = None
        runtime._restart_scheduled_at_iso = None
        runtime._restart_reason_keys = set()
        runtime._restart_triggered = False
        runtime._pending_restart_settings = {}
        runtime._cloud_config_snapshot = {}
        runtime.pipeline = _PipelineConfigStub()
        runtime.camera_manager = SimpleNamespace(
            _camera_username="",
            _camera_password="",
            set_credentials=Mock(),
        )
        runtime.firebase = SimpleNamespace(write_settings_runtime_status=Mock())
        runtime.detector = SimpleNamespace(
            policy=SimpleNamespace(high_risk_threshold=0.8),
            update_policy=Mock(),
            update_behavior_config=Mock(return_value={
                "allow_action_only_escalation": True,
                "action_only_threshold": 0.92,
                "action_only_min_hits": 4,
            }),
        )

        runtime._on_cloud_config(
            {
                "alert_enabled": False,
                "active_time_start": "08:00",
                "active_time_end": "22:00",
                "alert_sensitivity": 0.63,
                "alert_cooldown_seconds": 14,
                "confidence_threshold": 0.47,
                "detection_interval": 3,
                "box_thickness": 1,
                "font_scale": 0.4,
                "hud_mode": "minimal",
                "camera_password": "secret",
                "allow_action_only_escalation": True,
                "action_only_threshold": 0.92,
                "action_only_min_hits": 4,
                "camera_username": "admin",
            }
        )

        runtime.detector.update_policy.assert_called_once()
        runtime.detector.update_behavior_config.assert_called_once()
        runtime.camera_manager.set_credentials.assert_called_once_with(
            camera_username="admin",
            camera_password="secret",
        )
        behavior_patch = runtime.detector.update_behavior_config.call_args.args[0]
        self.assertTrue(behavior_patch["allow_action_only_escalation"])
        self.assertEqual(behavior_patch["action_only_min_hits"], 4)
        policy_patch = runtime.detector.update_policy.call_args.args[0]
        self.assertEqual(policy_patch["cooldown_seconds"], 14)
        self.assertAlmostEqual(policy_patch["suspicious_threshold"], 0.63)
        self.assertGreaterEqual(policy_patch["high_risk_threshold"], 0.63)
        self.assertFalse(runtime.alert_enabled)
        self.assertEqual(runtime.active_time_start, "08:00")
        self.assertEqual(runtime.active_time_end, "22:00")
        self.assertEqual(runtime.display_box_thickness, 1)
        self.assertEqual(runtime.display_hud_mode, "minimal")
        self.assertEqual(runtime._pending_restart_settings.get("camera_username"), "admin")
        self.assertEqual(runtime.pipeline.calls[-1]["detection_interval"], 3)
        runtime.firebase.write_settings_runtime_status.assert_called_once()
        status_payload = runtime.firebase.write_settings_runtime_status.call_args.args[0]
        self.assertIn("confidence_threshold", status_payload["applied_keys"])
        self.assertIn("allow_action_only_escalation", status_payload["applied_keys"])
        self.assertIn("camera_username", status_payload["restart_required_keys"])

    def test_process_pending_restart_stops_runtime_after_debounce(self) -> None:
        runtime = start_ai_box.AiboxRuntime.__new__(start_ai_box.AiboxRuntime)
        runtime._restart_due_monotonic = 0.0
        runtime._restart_reason_keys = {"camera_username"}
        runtime._restart_triggered = False
        runtime._restart_scheduled_at_iso = "2026-03-16T00:00:00+00:00"
        runtime.firebase = SimpleNamespace(write_settings_runtime_status=Mock())
        runtime.alert_enabled = True
        runtime.active_time_start = "00:00"
        runtime.active_time_end = "23:59"
        runtime.stop = Mock()

        with patch.object(start_ai_box.time, "monotonic", return_value=1.0):
            runtime._process_pending_restart()

        self.assertTrue(runtime._restart_triggered)
        runtime.stop.assert_called_once()
        runtime.firebase.write_settings_runtime_status.assert_called_once()
        payload = runtime.firebase.write_settings_runtime_status.call_args.args[0]
        self.assertEqual(payload["restart_state"], "triggered")
        self.assertIn("camera_username", payload["restart_pending_keys"])

    def test_alerts_enabled_at_respects_flag_and_schedule(self) -> None:
        runtime = start_ai_box.AiboxRuntime.__new__(start_ai_box.AiboxRuntime)
        runtime.alert_enabled = True
        runtime.active_time_start = "08:00"
        runtime.active_time_end = "18:00"

        inside = datetime.datetime(2026, 3, 16, 9, 30).timestamp()
        outside = datetime.datetime(2026, 3, 16, 19, 0).timestamp()

        self.assertTrue(runtime._alerts_enabled_at(inside))
        self.assertFalse(runtime._alerts_enabled_at(outside))

        runtime.alert_enabled = False
        self.assertFalse(runtime._alerts_enabled_at(inside))


class _RuntimeMainStub:
    def __init__(self, *_args, **_kwargs) -> None:
        self.stopped = False

    async def run_dry_run(self, seconds: float = 2.0, strict: bool = True) -> None:
        if strict:
            raise start_ai_box.DryRunValidationError(["forced strict failure"])
        await asyncio.sleep(0)

    async def run(self) -> None:
        await asyncio.sleep(0)

    def stop(self) -> None:
        self.stopped = True


class _RuntimeMainPassStub(_RuntimeMainStub):
    async def run_dry_run(self, seconds: float = 2.0, strict: bool = True) -> None:
        await asyncio.sleep(0)


class TestMainDryRunModes(unittest.TestCase):
    def test_main_dry_run_strict_returns_2_on_validation_failure(self) -> None:
        args = argparse.Namespace(
            device_config="configs/device_config.yaml",
            model_config="configs/model_config.yaml",
            max_frames=None,
            display=False,
            save_rendered=False,
            rendered_output=None,
            sample_video=None,
            dry_run=True,
            dry_run_seconds=0.1,
            strict=True,
        )

        with patch.object(start_ai_box, "parse_args", return_value=args), patch.object(
            start_ai_box, "_load_yaml", side_effect=[{}, {}]
        ), patch.object(start_ai_box, "_resolve_paths", side_effect=lambda base, cfg: cfg), patch.object(
            start_ai_box, "configure_logging", lambda *_args, **_kwargs: None
        ), patch.object(start_ai_box.signal, "signal", lambda *_args, **_kwargs: None), patch.object(
            start_ai_box, "AiboxRuntime", _RuntimeMainStub
        ):
            with self.assertLogs("aibox.start", level="ERROR") as captured:
                self.assertEqual(start_ai_box.main(), 2)
            self.assertTrue(any("Dry-run validation failed" in entry for entry in captured.output))

    def test_main_dry_run_non_strict_returns_0(self) -> None:
        args = argparse.Namespace(
            device_config="configs/device_config.yaml",
            model_config="configs/model_config.yaml",
            max_frames=None,
            display=False,
            save_rendered=False,
            rendered_output=None,
            sample_video=None,
            dry_run=True,
            dry_run_seconds=0.1,
            strict=False,
        )

        with patch.object(start_ai_box, "parse_args", return_value=args), patch.object(
            start_ai_box, "_load_yaml", side_effect=[{}, {}]
        ), patch.object(start_ai_box, "_resolve_paths", side_effect=lambda base, cfg: cfg), patch.object(
            start_ai_box, "configure_logging", lambda *_args, **_kwargs: None
        ), patch.object(start_ai_box.signal, "signal", lambda *_args, **_kwargs: None), patch.object(
            start_ai_box, "AiboxRuntime", _RuntimeMainPassStub
        ):
            self.assertEqual(start_ai_box.main(), 0)


class TestSampleVideoOverride(unittest.TestCase):
    def test_resolve_paths_falls_back_to_project_root_for_secrets(self) -> None:
        cfg = {
            "firebase": {"credential_path": "./secrets/smart-sbc-alert-firebase-adminsdk-fbsvc-f2e0c6544a.json"},
            "recording": {"output_dir": "./data/results"},
        }

        out = start_ai_box._resolve_paths(PROJECT_ROOT / "configs", cfg)

        self.assertEqual(
            Path(out["firebase"]["credential_path"]),
            (PROJECT_ROOT / "secrets" / "smart-sbc-alert-firebase-adminsdk-fbsvc-f2e0c6544a.json").resolve(),
        )
        self.assertEqual(
            Path(out["recording"]["output_dir"]),
            (PROJECT_ROOT / "data" / "results").resolve(),
        )

    def test_sample_video_override_replaces_rtsp_urls(self) -> None:
        sample = PROJECT_ROOT / "data" / "sample_videos" / "Video1.mp4"
        cfg = {"cameras": {"rtsp_urls": ["rtsp://example"]}}

        out = start_ai_box._apply_sample_video_override(cfg, str(sample))

        self.assertEqual(out["cameras"]["rtsp_urls"], [str(sample.resolve())])

    def test_sample_video_override_keeps_config_when_not_set(self) -> None:
        cfg = {"cameras": {"rtsp_urls": ["rtsp://example"]}}

        out = start_ai_box._apply_sample_video_override(cfg, None)

        self.assertEqual(out, cfg)


if __name__ == "__main__":
    unittest.main()

