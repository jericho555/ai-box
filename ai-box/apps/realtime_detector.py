#!/usr/bin/env python3.10
"""
Real-time suspicious behaviour detector, Python 3.10+ production build

Notes:
- Defensive model and cloud initialization
- Non blocking I/O for image receiving and inference
- Graceful shutdown, buffered recording and optional upload
- Designed to run as a single-file production utility
"""
from __future__ import annotations

import asyncio
import importlib
import logging
import os
import signal
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any, Callable, Deque, Optional, cast

import cv2
import numpy as np
import tensorflow as tf
import torch
from PIL import ImageFont
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _import_symbol(module_name: str, symbol_name: str) -> Any:
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


GStreamerServer = _import_symbol("networking.gstreamer_server", "GStreamerServer")

# optional dependency, handle gracefully if not installed
try:
    asone = importlib.import_module("asone")
    PoseEstimator = getattr(asone, "PoseEstimator", None)
    asone_draw = importlib.import_module("asone.utils.draw")
    plot_one_box_kpt = getattr(asone_draw, "plot_one_box_kpt", None)
    plot_skeleton_kpts = getattr(asone_draw, "plot_skeleton_kpts", None)
except Exception:
    asone = None  # type: ignore
    PoseEstimator = None  # type: ignore
    plot_one_box_kpt = None  # type: ignore
    plot_skeleton_kpts = None  # type: ignore

# firebase admin optional, handle absence gracefully
try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage
except Exception:
    firebase_admin = None  # type: ignore
    credentials = None  # type: ignore
    firestore = None  # type: ignore
    storage = None  # type: ignore

# ---------- logging ---------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S%z",
    force=True,
)
logger = logging.getLogger("detector")

# ---------- config ---------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Config:
    device_id: str = field(default_factory=lambda: os.getenv("DEVICE_ID", "device001"))
    firebase_key: Path = field(default_factory=lambda: Path(os.getenv("FIREBASE_KEY", "firebase_key.json")))
    firebase_bucket: str = field(default_factory=lambda: os.getenv("FIREBASE_BUCKET", "smart-sbc-alert.appspot.com"))
    weights_pose: Path = field(default_factory=lambda: Path(os.getenv("WEIGHTS_POSE", "weights/yolov7-w6-pose.pt")))
    weights_custom: Path = field(default_factory=lambda: Path(os.getenv("WEIGHTS_CUSTOM", "weights/best.pt")))
    weights_action: Path = field(default_factory=lambda: Path(os.getenv("WEIGHTS_ACTION", "asone/shopliftingmodel.h5")))
    font_path: Path = field(default_factory=lambda: Path(os.getenv("FONT_PATH", "asone/sfpro.ttf")))
    output_path: Path = field(default_factory=lambda: Path(os.getenv("OUTPUT_PATH", "output")))
    buffer_seconds: int = field(default_factory=lambda: int(os.getenv("BUFFER_SECONDS", "5")))
    frame_rate: int = field(default_factory=lambda: int(os.getenv("FRAME_RATE", "30")))
    detection_interval: float = field(default_factory=lambda: float(os.getenv("DETECTION_INTERVAL", "0")))
    conf_thres: float = field(default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.6")))
    alert_sensitivity: float = field(default_factory=lambda: float(os.getenv("ALERT_SENSITIVITY", "0.5")))
    consec_thres: int = field(default_factory=lambda: int(os.getenv("CONSECUTIVE_FRAMES_THRESHOLD", "3")))
    cooldown: int = field(default_factory=lambda: int(os.getenv("ALERT_COOLDOWN_SECONDS", "10")))
    active_start: Optional[str] = field(default_factory=lambda: os.getenv("ACTIVE_TIME_START"))
    active_end: Optional[str] = field(default_factory=lambda: os.getenv("ACTIVE_TIME_END"))
    display: bool = field(default_factory=lambda: os.getenv("DISPLAY", "false").lower() == "true")
    save_clips: bool = field(default_factory=lambda: os.getenv("SAVE_CLIPS", "true").lower() == "true")
    use_cuda: bool = field(default_factory=lambda: os.getenv("USE_CUDA", "true").lower() == "true")
    gst_bind: str = field(
        default_factory=lambda: os.getenv("GST_BIND") or os.getenv("ZMQ_URL", "udp://0.0.0.0:5555")
    )

    def __post_init__(self) -> None:
        self.output_path.mkdir(parents=True, exist_ok=True)
        # if user explicitly set FIREBASE_KEY and file missing, raise to avoid silent misconfig
        if os.getenv("FIREBASE_KEY") and not self.firebase_key.exists():
            raise FileNotFoundError(f"firebase key not found at {self.firebase_key}")

CFG = Config()

# ---------- firebase -------------------------------------------------------
DB = None
BUCKET = None
if firebase_admin is not None:
    try:
        if CFG.firebase_key.exists():
            cred = credentials.Certificate(str(CFG.firebase_key))
            firebase_admin.initialize_app(cred, {"storageBucket": CFG.firebase_bucket})
        else:
            firebase_admin.initialize_app()
        DB = firestore.client()
        BUCKET = storage.bucket()
        logger.info("Firebase initialized")
    except Exception as exc:
        logger.warning("Firebase initialization failed, continuing without cloud features: %s", exc)
else:
    logger.info("firebase_admin not installed, skipping firebase init")

# ---------- settings cache -------------------------------------------------
class SettingsCache:
    """
    Polls firestore for device settings, safer in many runtime environments
    than relying on snapshot listeners
    """
    def __init__(self, device_id: str, poll_interval: float = 5.0) -> None:
        self._device_id = device_id
        self._event = threading.Event()
        self._settings: dict[str, Any] = {}
        self._stop = threading.Event()
        self._poll_interval = poll_interval
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        if DB is None:
            logger.info("No firestore DB available, settings polling disabled")
            return
        while not self._stop.is_set():
            try:
                docs = DB.collection("device").where("deviceId", "==", self._device_id).limit(1).get()
                if docs:
                    doc = docs[0]
                    settings_ref = doc.reference.collection("settings").document("config")
                    snap = settings_ref.get()
                    if snap.exists:
                        self._settings = snap.to_dict() or {}
                        logger.info("Settings updated, keys: %s", list(self._settings.keys()))
                        self._event.set()
                else:
                    logger.debug("Device document not found for %s", self._device_id)
            except Exception as exc:
                logger.exception("Error while polling settings: %s", exc)
            time.sleep(self._poll_interval)

    def get(self, key: str, default: Any = None) -> Any:
        return self._settings.get(key, default)

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout)

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

SETTINGS = SettingsCache(CFG.device_id)

# ---------- models holder --------------------------------------------------
class Models:
    def __init__(self) -> None:
        try:
            has_cuda = torch.cuda.is_available() and CFG.use_cuda
        except Exception:
            has_cuda = False
        self.device = torch.device("cuda" if has_cuda else "cpu")
        self._pose: Optional["PoseEstimator"] = None
        self._human: Optional[YOLO] = None
        self._custom: Optional[YOLO] = None
        self._action: Optional[tf.keras.Model] = None
        self._font: Optional[ImageFont.FreeTypeFont] = None

    def pose(self) -> "PoseEstimator":
        pose_estimator_cls = PoseEstimator
        asone_module = asone
        if pose_estimator_cls is None or asone_module is None:
            raise RuntimeError("asone.PoseEstimator is not available")
        if self._pose is None:
            weights = str(CFG.weights_pose) if CFG.weights_pose.exists() else None
            pose_flag = getattr(asone_module, "YOLOV7_W6_POSE")
            pose_ctor = cast(Callable[..., Any], pose_estimator_cls)
            self._pose = pose_ctor(pose_flag, weights=weights, use_cuda=CFG.use_cuda)
            logger.info("Pose estimator loaded")
        return self._pose

    def human(self) -> YOLO:
        if self._human is None:
            self._human = YOLO("yolov8n.pt").to(self.device)
            logger.info("Human detector loaded")
        return self._human

    def custom(self) -> YOLO:
        if self._custom is None:
            weights = str(CFG.weights_custom) if CFG.weights_custom.exists() else "yolov8n.pt"
            self._custom = YOLO(weights).to(self.device)
            logger.info("Custom detector loaded with %s", weights)
        return self._custom

    def action(self) -> tf.keras.Model:
        if self._action is None:
            if not CFG.weights_action.exists():
                raise FileNotFoundError(f"action model not found at {CFG.weights_action}")
            self._action = tf.keras.models.load_model(str(CFG.weights_action))
            logger.info("Action model loaded")
        return self._action

    def font(self) -> ImageFont.FreeTypeFont:
        if self._font is None:
            p = str(CFG.font_path) if CFG.font_path.exists() else None
            try:
                self._font = ImageFont.truetype(p, 20) if p else ImageFont.load_default()
            except Exception:
                self._font = ImageFont.load_default()
        return self._font

MODELS = Models()

# ---------- helpers --------------------------------------------------------
def active_now(start: Optional[str], end: Optional[str]) -> bool:
    if not (start and end):
        return True
    try:
        t_start = dtime.fromisoformat(start)
        t_end = dtime.fromisoformat(end)
        now = datetime.now().astimezone().time()
        if t_start <= t_end:
            return t_start <= now <= t_end
        return now >= t_start or now <= t_end
    except Exception:
        logger.warning("Bad active time format, assuming active")
        return True

def upload(path: Path) -> None:
    if BUCKET is None:
        logger.warning("No storage bucket configured, skipping upload for %s", path)
        return
    try:
        blob = BUCKET.blob(f"incidents/{CFG.device_id}/{path.name}")
        blob.upload_from_filename(str(path))
        logger.info("Uploaded %s", blob.name)
        path.unlink(missing_ok=True)
    except Exception as exc:
        logger.exception("Upload failed for %s: %s", path, exc)

# ---------- detector -------------------------------------------------------
class Detector:
    def __init__(self) -> None:
        self.sequence: Deque[list[float]] = deque(maxlen=30)
        self.actions = np.array(["Shoplifting", "Normal State"])
        self.consec = 0
        self.last_alert = 0.0
        self.last_det = 0.0
        self.writer: Optional[Any] = None
        self.writer_start = 0.0
        self.file: Optional[Path] = None
        self.buffer: Deque[np.ndarray] = deque(maxlen=CFG.buffer_seconds * CFG.frame_rate)
        try:
            self.hub = GStreamerServer(bind_address=CFG.gst_bind)
            logger.info("GStreamer receiver listening on %s", CFG.gst_bind)
        except Exception as exc:
            logger.exception("Failed to create GStreamer receiver: %s", exc)
            raise
        self._stop = threading.Event()

    async def run(self) -> None:
        logger.info("Waiting for settings")
        SETTINGS.wait(timeout=30)
        loop = asyncio.get_event_loop()
        try:
            while not self._stop.is_set():
                try:
                    packet = await asyncio.to_thread(self.hub.recv)
                    if packet is None:
                        await asyncio.sleep(0.01)
                        continue
                    sender, frame = packet
                except Exception as exc:
                    logger.exception("Error receiving image: %s", exc)
                    await asyncio.sleep(0.5)
                    continue

                try:
                    resize = getattr(cv2, "resize")
                    frame = resize(frame, (640, 480))
                except Exception:
                    logger.exception("Failed to resize frame, skipping")
                    continue

                # append a copy to avoid later mutation issues
                self.buffer.append(frame.copy())

                if not active_now(
                    SETTINGS.get("active_time_start", CFG.active_start),
                    SETTINGS.get("active_time_end", CFG.active_end),
                ):
                    if CFG.display:
                        imshow = getattr(cv2, "imshow")
                        wait_key = getattr(cv2, "waitKey")
                        imshow("Camera", frame)
                        if wait_key(1) & 0xFF == ord("q"):
                            break
                    continue

                now = time.time()
                interval = float(SETTINGS.get("detection_interval", CFG.detection_interval) or 0.0)
                if interval and (now - self.last_det) < interval:
                    continue
                self.last_det = now

                alert = await loop.run_in_executor(None, self.infer, frame.copy())

                if SETTINGS.get("alert_enabled", True) and alert:
                    self.consec += 1
                else:
                    self.consec = 0

                if self.consec >= int(SETTINGS.get("consecutive_frames_threshold", CFG.consec_thres)):
                    cooldown = float(SETTINGS.get("alert_cooldown_seconds", CFG.cooldown))
                    if now - self.last_alert >= cooldown:
                        await loop.run_in_executor(None, self.start_rec, frame.copy())
                        self.last_alert = now
                        self.consec = 0
                else:
                    if self.writer:
                        await loop.run_in_executor(None, self.continue_rec, frame.copy())

                if CFG.display:
                    imshow = getattr(cv2, "imshow")
                    wait_key = getattr(cv2, "waitKey")
                    imshow("Camera", frame)
                    if wait_key(1) & 0xFF == ord("q"):
                        break
        except asyncio.CancelledError:
            logger.info("Run loop cancelled")
        finally:
            self.shutdown()


    def infer(self, img: np.ndarray) -> bool:
        try:
            # pose estimation
            pose_out = None
            if PoseEstimator is not None:
                try:
                    pose_estimator = cast(Any, MODELS.pose())
                    pose_out = pose_estimator.estimate_image(img)
                except Exception:
                    logger.exception("Pose estimation failed, proceeding without it")

            if pose_out is not None:
                with suppress(Exception):
                    arr = np.asarray(pose_out)
                    if arr.size:
                        kpts = arr[0].reshape(-1).tolist()
                        self.sequence.append(kpts)
                        try:
                            kpt2d = arr[0, 7:].T if arr.ndim >= 2 and arr.shape[1] > 7 else None
                            draw_skeleton = cast(Optional[Callable[..., Any]], plot_skeleton_kpts)
                            if kpt2d is not None and draw_skeleton is not None:
                                draw_skeleton(img, kpt2d, 3)
                        except Exception:
                            pass

            label = "Normal State"
            if len(self.sequence) == self.sequence.maxlen:
                try:
                    seq_array = np.expand_dims(list(self.sequence), axis=0)
                    pred = MODELS.action().predict(seq_array)
                    label = self.actions[np.argmax(pred)]
                except Exception:
                    logger.exception("Action prediction failed, treating as normal")

            thres: float = float(SETTINGS.get("confidence_threshold", CFG.conf_thres))
            sens: float = float(SETTINGS.get("alert_sensitivity", CFG.alert_sensitivity))

            human_detector = MODELS.human()
            custom_detector = MODELS.custom()

            res_h = human_detector.predict(img, verbose=False)[0]
            res_c = custom_detector.predict(img, verbose=False)[0]
            rectangle = getattr(cv2, "rectangle")
            put_text = getattr(cv2, "putText")
            font_hershey = getattr(cv2, "FONT_HERSHEY_SIMPLEX")

            alert = False
            for box, conf in zip(getattr(res_h.boxes, "xyxy", []), getattr(res_h.boxes, "conf", [])):
                if float(conf) < thres:
                    continue
                x1, y1, x2, y2 = map(int, box)
                for cbox, cconf in zip(getattr(res_c.boxes, "xyxy", []), getattr(res_c.boxes, "conf", [])):
                    if float(cconf) < (thres * sens):
                        continue
                    if label.lower().startswith("shoplift") or label.lower() == "shoplifting":
                        try:
                            draw_box = cast(Optional[Callable[..., Any]], plot_one_box_kpt)
                            if draw_box is not None:
                                draw_box([x1, y1, x2, y2], img, label=f"Person: {label}, Suspicious")
                            else:
                                rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                                put_text(img, f"Suspicious: {label}", (x1, y1 - 10), font_hershey, 0.5, (0, 0, 255), 2)
                        except Exception:
                            rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            put_text(img, f"Suspicious: {label}", (x1, y1 - 10), font_hershey, 0.5, (0, 0, 255), 2)
                        alert = True
            return alert
        except Exception as exc:
            logger.exception("Inference error: %s", exc)
            return False

    def start_rec(self, img: np.ndarray) -> None:
        if self.writer:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        self.file = CFG.output_path / f"incident_{ts}_{uid}.mp4"
        fourcc_fn = getattr(cv2, "VideoWriter_fourcc")
        writer_ctor = getattr(cv2, "VideoWriter")
        fourcc = fourcc_fn(*"mp4v")
        try:
            self.writer = writer_ctor(str(self.file), fourcc, CFG.frame_rate, (640, 480))
            self.writer_start = time.time()
            logger.info("Recording to %s", self.file.name)
            while self.buffer:
                frame = self.buffer.popleft()
                try:
                    self.writer.write(frame)
                except Exception:
                    logger.exception("Failed to write buffered frame")
            self.writer.write(img)
        except Exception:
            logger.exception("Failed to start video writer")
            if self.writer:
                try:
                    self.writer.release()
                except Exception:
                    pass
                self.writer = None
            self.file = None

    def continue_rec(self, img: np.ndarray) -> None:
        if not self.writer:
            return
        try:
            self.writer.write(img)
            if time.time() - self.writer_start > 10:
                self.finish_rec()
        except Exception:
            logger.exception("Error while writing frame")
            self.finish_rec()

    def finish_rec(self) -> None:
        if not self.writer:
            return
        try:
            self.writer.release()
            logger.info("Finished recording %s", self.file.name if self.file else "unknown")
            if CFG.save_clips and self.file:
                threading.Thread(target=upload, args=(self.file,), daemon=True).start()
        except Exception:
            logger.exception("Error finishing recording")
        finally:
            self.writer = None
            self.file = None

    def shutdown(self) -> None:
        logger.info("Shutting down detector")
        self._stop.set()
        try:
            if self.writer:
                self.finish_rec()
            with suppress(Exception):
                self.hub.close()
            destroy_windows = getattr(cv2, "destroyAllWindows")
            destroy_windows()
        except Exception:
            logger.exception("Error during shutdown")

# ---------- entrypoint ----------------------------------------------------
detector = Detector()

def _sig(signum: int, frame: Any) -> None:
    logger.info("Shutdown signal received")
    SETTINGS.shutdown()
    detector.shutdown()
    try:
        loop = asyncio.get_event_loop()
        for task in asyncio.all_tasks(loop):
            task.cancel()
    except Exception:
        pass
    sys.exit(0)

signal.signal(signal.SIGINT, _sig)
signal.signal(signal.SIGTERM, _sig)

async def main() -> None:
    await detector.run()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt, exiting")
    except Exception as exc:
        logger.exception("Unhandled exception in main: %s", exc)
    finally:
        SETTINGS.shutdown()
        detector.shutdown()


