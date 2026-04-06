from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass
import importlib
import threading
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional runtime dependency
    YOLO = None

try:
    import tensorflow as tf
except Exception:  # pragma: no cover - optional runtime dependency
    tf = None

try:
    asone = importlib.import_module("asone")
    PoseEstimator = getattr(asone, "PoseEstimator", None)
except Exception:  # pragma: no cover - optional runtime dependency
    asone = None
    PoseEstimator = None


@dataclass
class PipelineResult:
    action_score: float
    person_confidence: float
    object_labels: list[str]
    person_detections: list["_PersonDetection"]
    object_detections: list["_ObjectDetection"]
    pose_keypoints: list[list[tuple[float, float, float]]]
    action_label: str
    track_key: str


@dataclass
class _PersonDetection:
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass
class _ObjectDetection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    suspicious: bool


@dataclass
class _TrackFusionState:
    action_score: float
    person_confidence: float
    label_hits: dict[str, int]
    last_seen_frame: int


@dataclass
class _TrackMemory:
    bbox: tuple[float, float, float, float]
    confidence: float
    last_seen_frame: int



class MultiModelPipeline:
    """Coordinates person/object/pose/action signals with graceful fallback."""

    def reset_normal_counter(self, track_key: str) -> None:
        """
        Reset the normal frame counter for a given track to 0.
        """
        self._track_normal_counters[track_key] = 0

    def should_skip_track(self, track_key: str) -> bool:
        """
        Return True if the track should be skipped (e.g., if the normal counter exceeds early_exit_normal_frames).
        Returns False if the track is not present or threshold not reached.
        """
        count = self._track_normal_counters.get(track_key, 0)
        return count >= self.early_exit_normal_frames

    def update_normal_counter(self, track_key: str, is_normal: bool) -> int:
        """
        Update the normal frame counter for a given track. If is_normal is True, increment the counter;
        otherwise, reset it to 0. Returns the updated counter value.
        """
        if is_normal:
            self._track_normal_counters[track_key] = self._track_normal_counters.get(track_key, 0) + 1
        else:
            self._track_normal_counters[track_key] = 0
        return self._track_normal_counters[track_key]

    def _update_track_window(self, track_key: str, pose_score: float, classifier_score: float, is_suspicious: bool) -> None:
        """Update the sliding window for fusion/alert logic for each track."""
        window = self._track_windows.setdefault(track_key, deque(maxlen=self.fusion_window_size))
        window.append((pose_score, classifier_score, is_suspicious))
        if not is_suspicious:
            self._track_normal_counters[track_key] = self._track_normal_counters.get(track_key, 0) + 1
        else:
            self._track_normal_counters[track_key] = 0

    def __init__(self, model_cfg: Dict[str, Any], project_root: Path, logger: Any, pipeline_cfg: dict = None) -> None:
        self.model_cfg = model_cfg
        self.project_root = project_root
        self.logger = logger
        pipeline_cfg = pipeline_cfg or {}
        # Pipeline scheduling and fusion parameters
        self.detection_interval_frames = int(pipeline_cfg.get("detection_interval_frames", 5))
        self.pose_interval_frames = int(pipeline_cfg.get("pose_interval_frames", 3))
        self.classifier_interval_frames = int(pipeline_cfg.get("classifier_interval_frames", 3))
        self.fusion_window_size = int(pipeline_cfg.get("fusion_window_size", 10))
        self.fusion_pose_weight = float(pipeline_cfg.get("fusion_pose_weight", 0.5))
        self.fusion_classifier_weight = float(pipeline_cfg.get("fusion_classifier_weight", 0.5))
        self.fusion_alert_threshold = float(pipeline_cfg.get("fusion_alert_threshold", 0.8))
        self.fusion_min_suspicious_frames = int(pipeline_cfg.get("fusion_min_suspicious_frames", 3))
        self.early_exit_normal_frames = int(pipeline_cfg.get("early_exit_normal_frames", 5))

        self.person_cfg = dict(model_cfg.get("person_detector", {}))
        self.object_cfg = dict(model_cfg.get("object_detector", {}))
        self.pose_cfg = dict(model_cfg.get("pose_estimator", {}))
        self.action_cfg = dict(model_cfg.get("action_classifier", {}))

        self._person_detector: Any = None
        self._object_detector: Any = None
        self._pose_estimator: Any = None
        self._action_model: Any = None

        # Thread-safe lazy-init lock (double-checked locking pattern)
        self._model_lock = threading.Lock()

        self._warned_missing: set[str] = set()

        self._frame_count: dict[str, int] = {}
        self._previous_gray: dict[str, np.ndarray] = {}

        self._sequence_len = max(4, int(self.action_cfg.get("sequence_length", 30)))
        self._keypoint_seq: dict[str, Deque[np.ndarray]] = {}

        self._person_interval = max(1, int(self.person_cfg.get("inference_interval", 1)))
        self._object_interval = max(1, int(self.object_cfg.get("inference_interval", 1)))
        self._pose_interval = max(1, int(self.pose_cfg.get("inference_interval", 2)))

        suspicious_labels = self.object_cfg.get("suspicious_labels", ["suspicious", "backpack", "bag"])
        self._suspicious_labels = {self._normalize_label(str(item)) for item in suspicious_labels}
        allowed_labels = self.object_cfg.get("allowed_labels", [])
        self._allowed_object_labels = {
            self._normalize_label(str(item)) for item in allowed_labels if str(item).strip()
        }

        # --- CLASS LABEL MAPPING ---
        # best.pt detector: ['normal', 'suspicious']
        # pose/action model: ['normal', 'shoplifting']
        # These are enforced below for clarity and robustness.
        self._detector_class_labels = ["normal", "suspicious"]
        self._action_class_labels = ["normal", "shoplifting"]
        # Index of 'shoplifting' in action model output (default 1 for [normal, shoplifting])
        self._action_positive_index = int(self.action_cfg.get("positive_class_index", 1))

        self._fusion_cfg = dict(self.action_cfg.get("track_fusion", {}))
        self._fusion_enabled = bool(self._fusion_cfg.get("enabled", True))
        self._fusion_alpha = float(self._fusion_cfg.get("score_smoothing", 0.35))
        self._label_decay = max(1, int(self._fusion_cfg.get("label_decay", 1)))
        self._label_min_hits = max(1, int(self._fusion_cfg.get("label_min_hits", 2)))
        self._max_idle_frames = max(1, int(self._fusion_cfg.get("max_idle_frames", 45)))
        self._fusion_state: dict[str, _TrackFusionState] = {}
        self._track_memory: dict[str, dict[int, _TrackMemory]] = {}
        self._active_track_id: dict[str, int] = {}
        self._next_track_id: dict[str, int] = {}

        self._track_iou_threshold = float(self._fusion_cfg.get("iou_threshold", 0.2))
        self._track_distance_threshold = float(self._fusion_cfg.get("centroid_distance_threshold", 120.0))

        # ---- Edge-optimisation settings ----
        _on_cuda = str(model_cfg.get("device", "cpu")).lower() == "cuda"
        self._use_fp16: bool = bool(model_cfg.get("use_fp16", False)) and _on_cuda
        self._tensorrt_enabled: bool = bool(model_cfg.get("tensorrt_enabled", False))
        # Parallel inference: run person / object / pose detectors concurrently.
        # Disable on memory-constrained devices (e.g. Jetson Nano) if OOM occurs.
        self._parallel_inference: bool = bool(model_cfg.get("parallel_inference", False))
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=3, thread_name_prefix="pipeline")
            if self._parallel_inference
            else None
        )

        # --- Sliding window and fusion state for each track ---
        self._track_windows = {}  # track_key -> deque of (pose_score, classifier_score, is_suspicious)
        self._track_normal_counters = {}  # track_key -> count of consecutive normal frames

    def close(self) -> None:
        """Shut down the internal thread-pool executor (if parallel_inference is on)."""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def warmup(self, warmup_frames: int = 2) -> None:
        """
        Pre-compile CUDA kernels by running dummy inference through every enabled model.
        Call once at startup *after* ``apply_torch_optimizations()`` and before
        the first real camera frame arrives.  Avoids a latency spike on the first
        live frame.
        """
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _cam = "_warmup_"
        self.logger.info("Running model warmup (%d frame(s))…", warmup_frames)
        for _ in range(warmup_frames):
            try:
                self.infer(camera_id=_cam, frame=dummy)
            except Exception as exc:
                self.logger.warning("Warmup inference failed (non-fatal): %s", exc)
        # Purge synthetic warmup state so it doesn't pollute real tracks
        self._frame_count.pop(_cam, None)
        self._previous_gray.pop(_cam, None)
        for key in [k for k in self._keypoint_seq if k.startswith(_cam)]:
            self._keypoint_seq.pop(key, None)
        for key in [k for k in self._fusion_state if k.startswith(_cam)]:
            self._fusion_state.pop(key, None)
        self._track_memory.pop(_cam, None)
        self._active_track_id.pop(_cam, None)
        self._next_track_id.pop(_cam, None)
        self.logger.info("Model warmup complete")

    def validate(self) -> list[str]:
        failures: list[str] = []

        if self.person_cfg.get("enabled", False) and YOLO is None:
            failures.append("person_detector.enabled=true but ultralytics is not available")
        if self.object_cfg.get("enabled", False) and YOLO is None:
            failures.append("object_detector.enabled=true but ultralytics is not available")
        if self.pose_cfg.get("enabled", False) and (PoseEstimator is None or asone is None):
            failures.append("pose_estimator.enabled=true but asone pose runtime is not available")
        if self.action_cfg.get("enabled", False) and tf is None:
            failures.append("action_classifier.enabled=true but tensorflow is not available")

        if not (0.0 <= self._fusion_alpha <= 1.0):
            failures.append("action_classifier.track_fusion.score_smoothing must be between 0 and 1")
        if self._track_iou_threshold < 0.0:
            failures.append("action_classifier.track_fusion.iou_threshold must be >= 0")
        if self._track_distance_threshold <= 0.0:
            failures.append("action_classifier.track_fusion.centroid_distance_threshold must be > 0")

        action_path = self.action_cfg.get("model_path")
        if self.action_cfg.get("enabled", False) and isinstance(action_path, str) and action_path.strip():
            candidate = self._resolve_path(action_path)
            if not candidate.exists():
                failures.append(f"action classifier model_path does not exist: {candidate}")

        return failures

    def apply_runtime_config(self, cfg: Dict[str, Any]) -> dict[str, Any]:
        """Hot-apply supported runtime overrides from remote device settings."""
        applied: dict[str, Any] = {}

        if "confidence_threshold" in cfg:
            try:
                threshold = float(cfg["confidence_threshold"])
                self.person_cfg["confidence_threshold"] = threshold
                self.object_cfg["confidence_threshold"] = threshold
                applied["confidence_threshold"] = threshold
            except (TypeError, ValueError):
                pass

        if "detection_interval" in cfg:
            try:
                interval = max(1, int(cfg["detection_interval"]))
                self.person_cfg["inference_interval"] = interval
                self.object_cfg["inference_interval"] = interval
                self.pose_cfg["inference_interval"] = interval
                self._person_interval = interval
                self._object_interval = interval
                self._pose_interval = interval
                applied["detection_interval"] = interval
            except (TypeError, ValueError):
                pass

        if "model_selection" in cfg:
            model_selection = str(cfg["model_selection"] or "").strip()
            if model_selection:
                self.object_cfg["model_path"] = model_selection
                self._object_detector = None
                applied["model_selection"] = model_selection

        return applied

    def infer(self, camera_id: str, frame: np.ndarray) -> PipelineResult:
        frame_idx = self._frame_count.get(camera_id, 0) + 1
        self._frame_count[camera_id] = frame_idx

        motion = self._compute_motion(camera_id, frame)

        if self._executor is not None:
            # ---- Parallel: person / object / pose run concurrently ----
            fut_person: Future = self._executor.submit(self._detect_person_detections, frame, frame_idx)
            fut_object: Future = self._executor.submit(self._detect_object_data, frame, frame_idx)
            fut_pose: Future = self._executor.submit(self._extract_pose_features, frame, frame_idx)
            detections = fut_person.result()
            labels, object_detections = fut_object.result()
            pose_features, pose_keypoints = fut_pose.result()
        else:
            # ---- Sequential (default / safe path) ---------------------
            detections = self._detect_person_detections(frame, frame_idx)
            labels, object_detections = self._detect_object_data(frame, frame_idx)
            pose_features, pose_keypoints = self._extract_pose_features(frame, frame_idx)

        track_key, person_conf = self._resolve_track(camera_id=camera_id, frame_idx=frame_idx, detections=detections)
        action_score, action_label = self._predict_action(track_key, pose_features)

        # If action model is inactive, use motion as a conservative fallback score.
        if action_score <= 0.0:
            action_score = motion

        if not action_label:
            action_label = self._fallback_action_label(action_score)

        # If person model is inactive, derive a weak confidence from motion.
        if person_conf <= 0.0:
            person_conf = min(1.0, 0.4 + motion)

        if motion >= 0.75 and "suspicious" not in labels:
            labels.append("suspicious")

        if self._fusion_enabled:
            action_score, person_conf, labels = self._apply_track_fusion(
                track_key=track_key,
                frame_idx=frame_idx,
                action_score=action_score,
                person_confidence=person_conf,
                labels=labels,
            )

        # --- Sliding window update for fusion/alert logic ---
        # For now, treat action_score as classifier_score, and use pose_features if available
        pose_score = float(pose_features[0]) if pose_features is not None and hasattr(pose_features, '__len__') and len(pose_features) > 0 else 0.0
        classifier_score = float(action_score)
        is_suspicious = (classifier_score > self.fusion_alert_threshold)
        self._update_track_window(track_key, pose_score, classifier_score, is_suspicious)

        return PipelineResult(
            action_score=float(np.clip(action_score, 0.0, 1.0)),
            person_confidence=float(np.clip(person_conf, 0.0, 1.0)),
            object_labels=labels,
            person_detections=detections,
            object_detections=object_detections,
            pose_keypoints=pose_keypoints,
            action_label=action_label,
            track_key=track_key,
        )

    def _apply_track_fusion(
        self,
        track_key: str,
        frame_idx: int,
        action_score: float,
        person_confidence: float,
        labels: list[str],
    ) -> tuple[float, float, list[str]]:
        state = self._fusion_state.get(track_key)
        if state is None or (frame_idx - state.last_seen_frame) > self._max_idle_frames:
            state = _TrackFusionState(
                action_score=action_score,
                person_confidence=person_confidence,
                label_hits={label: self._label_min_hits for label in labels},
                last_seen_frame=frame_idx,
            )
            self._fusion_state[track_key] = state
            return action_score, person_confidence, labels

        alpha = self._fusion_alpha
        state.action_score = (alpha * action_score) + ((1.0 - alpha) * state.action_score)
        state.person_confidence = (alpha * person_confidence) + ((1.0 - alpha) * state.person_confidence)
        state.last_seen_frame = frame_idx

        current = {str(label).lower() for label in labels}
        for label in list(state.label_hits.keys()):
            if label in current:
                state.label_hits[label] = min(state.label_hits[label] + 1, self._label_min_hits + 2)
            else:
                state.label_hits[label] -= self._label_decay
                if state.label_hits[label] <= 0:
                    del state.label_hits[label]

        for label in current:
            if label not in state.label_hits:
                state.label_hits[label] = 1

        fused_labels = [label for label, hits in state.label_hits.items() if hits >= self._label_min_hits]
        if "suspicious" in current and "suspicious" not in fused_labels:
            fused_labels.append("suspicious")

        return state.action_score, state.person_confidence, fused_labels

    def _compute_motion(self, camera_id: str, frame: np.ndarray) -> float:
        cvt_color = getattr(cv2, "cvtColor")
        bgr_to_gray = getattr(cv2, "COLOR_BGR2GRAY")
        absdiff = getattr(cv2, "absdiff")

        gray = cvt_color(frame, bgr_to_gray)
        prev = self._previous_gray.get(camera_id)
        self._previous_gray[camera_id] = gray
        if prev is None:
            return 0.0
        diff = absdiff(prev, gray)
        return float(np.mean(diff) / 255.0)

    def _detect_person_detections(self, frame: np.ndarray, frame_idx: int) -> list[_PersonDetection]:
        if not self.person_cfg.get("enabled", False):
            return []
        if frame_idx % self._person_interval != 0:
            return []

        detector = self._get_person_detector()
        if detector is None:
            return []

        threshold = float(self.person_cfg.get("confidence_threshold", 0.35))
        try:
            result = self._run_detector(detector, frame)[0]
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                return []
            detections: list[_PersonDetection] = []
            names = getattr(detector, "names", {})
            for bbox, conf, cls_idx in zip(boxes.xyxy, boxes.conf, boxes.cls):
                class_name = str(names.get(int(cls_idx), int(cls_idx))).lower()
                if class_name != "person":
                    continue
                score = float(conf)
                if score >= threshold:
                    x1, y1, x2, y2 = [float(v) for v in bbox]
                    detections.append(_PersonDetection(bbox=(x1, y1, x2, y2), confidence=score))
            return detections
        except Exception as exc:  # pragma: no cover
            self._warn_once("person_detect", f"Person detector failed, falling back: {exc}")
            return []

    def _resolve_track(
        self,
        camera_id: str,
        frame_idx: int,
        detections: list[_PersonDetection],
    ) -> tuple[str, float]:
        if not self._fusion_enabled or not detections:
            return f"{camera_id}:global", (max((det.confidence for det in detections), default=0.0))

        tracks = self._track_memory.setdefault(camera_id, {})
        self._evict_stale_tracks(camera_id=camera_id, frame_idx=frame_idx)

        preferred_track = self._active_track_id.get(camera_id)
        best_track: Optional[int] = None
        best_det: Optional[_PersonDetection] = None
        best_score = float("-inf")

        for det in detections:
            assigned_track, match_score = self._match_track(camera_id=camera_id, detection=det)
            if preferred_track is not None and assigned_track == preferred_track:
                match_score += 0.15
            if match_score > best_score:
                best_score = match_score
                best_track = assigned_track
                best_det = det

        if best_det is None:
            return f"{camera_id}:global", 0.0

        if best_track is None:
            best_track = self._next_track_id.get(camera_id, 1)
            self._next_track_id[camera_id] = best_track + 1

        tracks[best_track] = _TrackMemory(
            bbox=best_det.bbox,
            confidence=best_det.confidence,
            last_seen_frame=frame_idx,
        )
        self._active_track_id[camera_id] = best_track
        return f"{camera_id}:{best_track}", best_det.confidence

    def _match_track(self, camera_id: str, detection: _PersonDetection) -> tuple[Optional[int], float]:
        tracks = self._track_memory.get(camera_id, {})
        best_track: Optional[int] = None
        best_score = -1.0

        for track_id, track in tracks.items():
            iou = self._bbox_iou(track.bbox, detection.bbox)
            centroid_dist = self._bbox_centroid_distance(track.bbox, detection.bbox)
            distance_score = max(0.0, 1.0 - (centroid_dist / self._track_distance_threshold))
            score = (0.7 * iou) + (0.3 * distance_score)
            if iou < self._track_iou_threshold and centroid_dist > self._track_distance_threshold:
                continue
            if score > best_score:
                best_score = score
                best_track = track_id

        return best_track, best_score

    def _evict_stale_tracks(self, camera_id: str, frame_idx: int) -> None:
        tracks = self._track_memory.get(camera_id)
        if not tracks:
            return
        for track_id in list(tracks.keys()):
            if frame_idx - tracks[track_id].last_seen_frame > self._max_idle_frames:
                del tracks[track_id]
                self._fusion_state.pop(f"{camera_id}:{track_id}", None)
                self._keypoint_seq.pop(f"{camera_id}:{track_id}", None)
        if not tracks:
            self._track_memory.pop(camera_id, None)
            self._active_track_id.pop(camera_id, None)

    def _detect_object_data(self, frame: np.ndarray, frame_idx: int) -> tuple[list[str], list[_ObjectDetection]]:
        if not self.object_cfg.get("enabled", False):
            return [], []
        if frame_idx % self._object_interval != 0:
            return [], []

        detector = self._get_object_detector()
        if detector is None:
            return [], []

        threshold = float(self.object_cfg.get("confidence_threshold", 0.45))
        labels: list[str] = []
        detections: list[_ObjectDetection] = []
        try:
            result = self._run_detector(detector, frame)[0]
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                return labels, detections
            names = getattr(detector, "names", {})
            for bbox, conf, cls_idx in zip(boxes.xyxy, boxes.conf, boxes.cls):
                score = float(conf)
                if score < threshold:
                    continue
                class_name = str(names.get(int(cls_idx), int(cls_idx))).lower()
                normalized_name = self._normalize_label(class_name)
                if class_name == "person":
                    continue
                if self._allowed_object_labels and normalized_name not in self._allowed_object_labels:
                    continue
                suspicious = normalized_name in self._suspicious_labels
                if suspicious and class_name not in labels:
                    labels.append(class_name)
                x1, y1, x2, y2 = [float(v) for v in bbox]
                detections.append(
                    _ObjectDetection(
                        label=class_name,
                        confidence=score,
                        bbox=(x1, y1, x2, y2),
                        suspicious=suspicious,
                    )
                )
            return labels, detections
        except Exception as exc:  # pragma: no cover
            self._warn_once("object_detect", f"Object detector failed, falling back: {exc}")
            return [], []

    def _run_detector(self, detector: Any, frame: np.ndarray) -> Any:
        """Run detector inference with a compatibility fallback for wrappers that do not accept `half`."""
        try:
            return detector.predict(frame, verbose=False, half=self._use_fp16)
        except TypeError:
            return detector.predict(frame, verbose=False)

    def _extract_pose_features(
        self,
        frame: np.ndarray,
        frame_idx: int,
    ) -> tuple[Optional[np.ndarray], list[list[tuple[float, float, float]]]]:
        if not self.pose_cfg.get("enabled", False):
            return None, []
        if frame_idx % self._pose_interval != 0:
            return None, []

        estimator = self._get_pose_estimator()
        if estimator is None:
            return None, []

        try:
            pose_output = estimator.estimate_image(frame)
            if pose_output is None or len(pose_output) == 0:
                return None, []
            array = np.asarray(pose_output)
            if array.ndim == 1:
                return array.astype(np.float32), []
            if array.shape[1] > 7:
                features = array[0, 7:].astype(np.float32)
                return features, self._extract_pose_keypoints(array)
            return array[0].astype(np.float32), []
        except Exception as exc:  # pragma: no cover
            self._warn_once("pose_extract", f"Pose estimator failed, falling back: {exc}")
            return None, []

    def _predict_action(self, track_key: str, feature_vector: Optional[np.ndarray]) -> tuple[float, str]:
        if not self.action_cfg.get("enabled", False) or feature_vector is None:
            return 0.0, ""

        model = self._get_action_model()
        if model is None:
            return 0.0, ""

        sequence = self._keypoint_seq.setdefault(track_key, deque(maxlen=self._sequence_len))
        vector = np.ravel(feature_vector.astype(np.float32))

        if sequence and vector.shape[0] != sequence[0].shape[0]:
            target = sequence[0].shape[0]
            if vector.shape[0] > target:
                vector = vector[:target]
            else:
                vector = np.pad(vector, (0, target - vector.shape[0]))

        sequence.append(vector)
        if len(sequence) < self._sequence_len:
            return 0.0, ""

        batch = np.expand_dims(np.asarray(sequence, dtype=np.float32), axis=0)
        try:
            prediction = np.asarray(model.predict(batch, verbose=0))
            if prediction.ndim >= 2 and prediction.shape[-1] > 1:
                class_idx = int(np.argmax(prediction[0]))
                idx = min(max(self._action_positive_index, 0), prediction.shape[-1] - 1)
                score = float(prediction[0, idx])
                label = self._action_class_label(class_idx)
                return score, label
            score = float(np.squeeze(prediction))
            return score, self._fallback_action_label(score)
        except Exception as exc:  # pragma: no cover
            self._warn_once("action_predict", f"Action classifier failed, falling back: {exc}")
            return 0.0, ""

    def _extract_pose_keypoints(self, array: np.ndarray) -> list[list[tuple[float, float, float]]]:
        all_people: list[list[tuple[float, float, float]]] = []
        if array.ndim != 2 or array.shape[1] <= 7:
            return all_people

        for row in array:
            flat = np.asarray(row[7:], dtype=np.float32)
            if flat.size < 3:
                continue
            usable = (flat.size // 3) * 3
            if usable <= 0:
                continue
            reshaped = flat[:usable].reshape(-1, 3)
            points = [(float(x), float(y), float(c)) for x, y, c in reshaped]
            all_people.append(points)
        return all_people

    def _action_class_label(self, class_idx: int) -> str:
        if 0 <= class_idx < len(self._action_class_labels):
            return self._action_class_labels[class_idx]
        return f"class-{class_idx}"

    def _fallback_action_label(self, score: float) -> str:
        threshold = float(self.action_cfg.get("suspicious_threshold", 0.55))
        if score >= threshold:
            return "shoplifting"
        return "normal"

    def _get_person_detector(self) -> Any:
        if self._person_detector is not None:
            return self._person_detector
        with self._model_lock:
            if self._person_detector is not None:  # double-check after acquiring lock
                return self._person_detector
            if YOLO is None:
                self._warn_once("person_missing", "ultralytics is unavailable; person detector disabled")
                return None
            model_path = str(self.person_cfg.get("model_path", "yolov8n.pt"))
            resolved = self._resolve_path(model_path)
            load_path = resolved
            if self._tensorrt_enabled:
                engine = resolved.with_suffix(".engine")
                if engine.exists():
                    load_path = engine
                    self.logger.info("Loading TRT engine for person detector: %s", engine)
                else:
                    self.logger.warning(
                        "tensorrt_enabled=true but no .engine found at %s; using .pt", engine
                    )
            try:
                self._person_detector = YOLO(str(load_path))
                return self._person_detector
            except Exception as exc:  # pragma: no cover
                self._warn_once("person_init", f"Failed to load person detector '{load_path}': {exc}")
                return None

    def _get_object_detector(self) -> Any:
        if self._object_detector is not None:
            return self._object_detector
        with self._model_lock:
            if self._object_detector is not None:
                return self._object_detector
            if YOLO is None:
                self._warn_once("object_missing", "ultralytics is unavailable; object detector disabled")
                return None
            model_path = str(self.object_cfg.get("model_path", "weights/yolov8n.pt"))
            resolved = self._resolve_path(model_path)
            load_path = resolved
            if self._tensorrt_enabled:
                engine = resolved.with_suffix(".engine")
                if engine.exists():
                    load_path = engine
                    self.logger.info("Loading TRT engine for object detector: %s", engine)
                else:
                    self.logger.warning(
                        "tensorrt_enabled=true but no .engine found at %s; using .pt", engine
                    )
            try:
                self._object_detector = YOLO(str(load_path))
                return self._object_detector
            except Exception as exc:  # pragma: no cover
                self._warn_once("object_init", f"Failed to load object detector '{load_path}': {exc}")
                return None

    def _get_pose_estimator(self) -> Any:
        if self._pose_estimator is not None:
            return self._pose_estimator
        if PoseEstimator is None or asone is None:
            self._warn_once("pose_missing", "asone pose runtime is unavailable; pose estimator disabled")
            return None

        use_cuda = bool(self.model_cfg.get("device", "cuda") == "cuda")
        weights = self.pose_cfg.get("model_path")
        weights_path = str(self._resolve_path(weights)) if isinstance(weights, str) and weights else None
        try:
            pose_flag = getattr(asone, "YOLOV7_W6_POSE")
            self._pose_estimator = PoseEstimator(pose_flag, weights=weights_path, use_cuda=use_cuda)
            return self._pose_estimator
        except Exception as exc:  # pragma: no cover
            self._warn_once("pose_init", f"Failed to load pose estimator: {exc}")
            return None

    def _get_action_model(self) -> Any:
        if self._action_model is not None:
            return self._action_model
        if tf is None:
            self._warn_once("action_missing", "tensorflow is unavailable; action classifier disabled")
            return None

        model_path = self.action_cfg.get("model_path")
        if not isinstance(model_path, str) or not model_path.strip():
            self._warn_once("action_path", "Action classifier enabled but model_path is empty")
            return None

        candidate = self._resolve_path(model_path)
        if not candidate.exists():
            self._warn_once("action_path_missing", f"Action model does not exist: {candidate}")
            return None

        try:
            self._action_model = tf.keras.models.load_model(str(candidate))
            return self._action_model
        except Exception as exc:  # pragma: no cover
            self._warn_once("action_init", f"Failed to load action model '{candidate}': {exc}")
            return None

    def _resolve_path(self, value: str | Path) -> Path:
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()

    def _warn_once(self, key: str, message: str) -> None:
        if key in self._warned_missing:
            return
        self._warned_missing.add(key)
        self.logger.warning(message)

    @staticmethod
    def _normalize_label(label: str) -> str:
        return "_".join(label.strip().lower().replace("-", " ").split())

    @staticmethod
    def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        if inter <= 0.0:
            return 0.0

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        denom = area_a + area_b - inter
        if denom <= 0.0:
            return 0.0
        return inter / denom

    @staticmethod
    def _bbox_centroid_distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        acx = (ax1 + ax2) * 0.5
        acy = (ay1 + ay2) * 0.5
        bcx = (bx1 + bx2) * 0.5
        bcy = (by1 + by2) * 0.5
        return float(((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5)

    def get_fusion_state(self, track_key: str):
        """
        Returns (fusion_score, suspicious_count, window_len) for the given track_key.
        - fusion_score: the current action_score from fusion state (float)
        - suspicious_count: number of frames in the window flagged as suspicious (int)
        - window_len: length of the sliding window (int)
        """
        fusion_score = 0.0
        suspicious_count = 0
        window_len = 0

        state = self._fusion_state.get(track_key)
        if state is not None:
            fusion_score = float(state.action_score)

        window = self._track_windows.get(track_key)
        if window is not None:
            suspicious_count = sum(1 for _, _, is_suspicious in window if is_suspicious)
            window_len = len(window)

        return fusion_score, suspicious_count, window_len
