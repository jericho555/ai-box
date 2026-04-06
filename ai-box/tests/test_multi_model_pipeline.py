from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

_SPEC = importlib.util.spec_from_file_location("multi_model_pipeline", PROJECT_ROOT / "core" / "multi_model_pipeline.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Unable to load multi_model_pipeline module for tests")
_multi_model_pipeline = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _multi_model_pipeline
_SPEC.loader.exec_module(_multi_model_pipeline)

MultiModelPipeline = _multi_model_pipeline.MultiModelPipeline


class _LoggerStub:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def warning(self, msg: str, *args) -> None:
        self.messages.append(msg % args if args else msg)


class _ActionModelStub:
    def predict(self, _batch, verbose: int = 0):
        return np.array([[0.85, 0.15]], dtype=np.float32)


class _BoxesStub:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)


class _ResultStub:
    def __init__(self, boxes: _BoxesStub):
        self.boxes = boxes


class _PersonDetectorStub:
    def __init__(self, frames: list[tuple[list[list[float]], list[float], list[float]]]) -> None:
        self.names = {0: "person"}
        self._frames = frames
        self._idx = 0

    def predict(self, _frame, verbose: bool = False):
        frame_idx = min(self._idx, len(self._frames) - 1)
        self._idx += 1
        xyxy, conf, cls = self._frames[frame_idx]
        return [_ResultStub(_BoxesStub(xyxy=xyxy, conf=conf, cls=cls))]


class _ObjectDetectorStub(_PersonDetectorStub):
    def __init__(self, frames: list[tuple[list[list[float]], list[float], list[float]]]) -> None:
        super().__init__(frames)
        self.names = {0: "person", 1: "hand in bag", 2: "object-in-bag", 3: "bottle"}


class TestMultiModelPipeline(unittest.TestCase):
    def test_infer_falls_back_to_motion_when_models_disabled(self) -> None:
        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": False},
                "object_detector": {"enabled": False},
                "pose_estimator": {"enabled": False},
                "action_classifier": {"enabled": False},
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )

        frame_a = np.zeros((64, 64, 3), dtype=np.uint8)
        frame_b = np.full((64, 64, 3), 255, dtype=np.uint8)

        first = pipeline.infer("cam-1", frame_a)
        second = pipeline.infer("cam-1", frame_b)

        self.assertGreaterEqual(first.action_score, 0.0)
        self.assertGreaterEqual(second.action_score, first.action_score)
        self.assertEqual(first.object_labels, [])
        self.assertEqual(first.person_detections, [])
        self.assertEqual(first.object_detections, [])
        self.assertEqual(first.pose_keypoints, [])

    def test_action_classifier_score_is_used_when_sequence_ready(self) -> None:
        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": False},
                "object_detector": {"enabled": False},
                "pose_estimator": {"enabled": False},
                "action_classifier": {
                    "enabled": True,
                    "sequence_length": 2,
                    "positive_class_index": 0,
                    "model_path": "asone/shopliftingmodel.h5",
                },
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )

        pipeline._action_model = _ActionModelStub()
        # Feed features directly to isolate action scoring behavior.
        score_1, label_1 = pipeline._predict_action("cam-1", np.array([1.0, 2.0], dtype=np.float32))
        score_2, label_2 = pipeline._predict_action("cam-1", np.array([1.0, 2.0], dtype=np.float32))
        score_3, label_3 = pipeline._predict_action("cam-1", np.array([1.0, 2.0], dtype=np.float32))
        score_4, label_4 = pipeline._predict_action("cam-1", np.array([1.0, 2.0], dtype=np.float32))

        self.assertEqual(score_1, 0.0)
        self.assertEqual(score_2, 0.0)
        self.assertEqual(score_3, 0.0)
        self.assertAlmostEqual(score_4, 0.85, places=5)
        self.assertEqual(label_1, "")
        self.assertEqual(label_2, "")
        self.assertEqual(label_3, "")
        self.assertEqual(label_4, "Suspicious")

    def test_track_fusion_smooths_and_persists_signal(self) -> None:
        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": False},
                "object_detector": {"enabled": False},
                "pose_estimator": {"enabled": False},
                "action_classifier": {
                    "enabled": False,
                    "track_fusion": {
                        "enabled": True,
                        "score_smoothing": 0.25,
                        "label_min_hits": 1,
                        "label_decay": 1,
                        "max_idle_frames": 10,
                    },
                },
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )

        frame_still = np.zeros((64, 64, 3), dtype=np.uint8)
        frame_motion = np.full((64, 64, 3), 255, dtype=np.uint8)

        pipeline.infer("cam-1", frame_still)
        high = pipeline.infer("cam-1", frame_motion)
        cooled = pipeline.infer("cam-1", frame_motion)

        self.assertIn("suspicious", high.object_labels)
        self.assertGreater(high.action_score, 0.2)
        self.assertGreater(cooled.action_score, 0.1)

    def test_track_fusion_can_be_disabled(self) -> None:
        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": False},
                "object_detector": {"enabled": False},
                "pose_estimator": {"enabled": False},
                "action_classifier": {
                    "enabled": False,
                    "track_fusion": {"enabled": False},
                },
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )

        frame_still = np.zeros((64, 64, 3), dtype=np.uint8)
        frame_motion = np.full((64, 64, 3), 255, dtype=np.uint8)

        pipeline.infer("cam-1", frame_still)
        pipeline.infer("cam-1", frame_motion)
        cooled = pipeline.infer("cam-1", frame_motion)

        self.assertLess(cooled.action_score, 0.05)

    def test_person_tracking_reuses_track_for_nearby_boxes(self) -> None:
        detector = _PersonDetectorStub(
            frames=[
                ([[10, 10, 60, 80]], [0.9], [0]),
                ([[14, 12, 64, 82]], [0.92], [0]),
            ]
        )

        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": True, "inference_interval": 1},
                "object_detector": {"enabled": False},
                "pose_estimator": {"enabled": False},
                "action_classifier": {
                    "enabled": False,
                    "track_fusion": {"enabled": True, "label_min_hits": 1, "max_idle_frames": 50},
                },
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )
        pipeline._person_detector = detector

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        pipeline.infer("cam-1", frame)
        pipeline.infer("cam-1", frame)

        self.assertEqual(pipeline._active_track_id.get("cam-1"), 1)
        self.assertIn("cam-1:1", pipeline._fusion_state)

    def test_person_tracking_creates_new_track_for_large_jump(self) -> None:
        detector = _PersonDetectorStub(
            frames=[
                ([[10, 10, 60, 80]], [0.9], [0]),
                ([[300, 300, 360, 380]], [0.91], [0]),
            ]
        )

        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": True, "inference_interval": 1},
                "object_detector": {"enabled": False},
                "pose_estimator": {"enabled": False},
                "action_classifier": {
                    "enabled": False,
                    "track_fusion": {
                        "enabled": True,
                        "label_min_hits": 1,
                        "max_idle_frames": 50,
                        "iou_threshold": 0.2,
                        "centroid_distance_threshold": 40,
                    },
                },
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )
        pipeline._person_detector = detector

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipeline.infer("cam-1", frame)
        pipeline.infer("cam-1", frame)

        self.assertEqual(pipeline._active_track_id.get("cam-1"), 2)
        self.assertIn("cam-1:2", pipeline._fusion_state)

    def test_object_allowlist_only_keeps_custom_labels(self) -> None:
        detector = _ObjectDetectorStub(
            frames=[
                (
                    [[10, 10, 60, 80], [70, 10, 120, 80], [130, 10, 190, 90], [200, 10, 250, 90]],
                    [0.9, 0.95, 0.9, 0.92],
                    [0, 1, 2, 3],
                )
            ]
        )

        pipeline = MultiModelPipeline(
            model_cfg={
                "person_detector": {"enabled": False},
                "object_detector": {
                    "enabled": True,
                    "inference_interval": 1,
                    "confidence_threshold": 0.4,
                    "allowed_labels": ["hand_in_bag", "object_in_bag"],
                    "suspicious_labels": ["hand_in_bag", "object_in_bag"],
                },
                "pose_estimator": {"enabled": False},
                "action_classifier": {"enabled": False},
            },
            project_root=PROJECT_ROOT,
            logger=_LoggerStub(),
        )
        pipeline._object_detector = detector

        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        result = pipeline.infer("cam-1", frame)

        self.assertEqual([obj.label for obj in result.object_detections], ["hand in bag", "object-in-bag"])
        self.assertEqual(result.object_labels, ["hand in bag", "object-in-bag"])


if __name__ == "__main__":
    unittest.main()

