from __future__ import annotations

import os
import queue
import threading
import tempfile
import importlib
from pathlib import Path
from typing import Optional

import cv2

from .firebase_client import FirebaseClient

get_logger = getattr(importlib.import_module("utils.logging"), "get_logger")

logger = get_logger(__name__)


class UploadManager:
    def __init__(self, firebase_client: FirebaseClient) -> None:
        self.firebase_client = firebase_client
        self._queue: queue.Queue[tuple[str, Optional[str], Optional[str]]] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)

    def start(self) -> None:
        self._stop_event.clear()
        if not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=2.0)

    def enqueue(
        self,
        local_path: str,
        remote_path: Optional[str] = None,
        incident_doc_id: Optional[str] = None,
    ) -> None:
        self._queue.put((local_path, remote_path, incident_doc_id))

    def _remote_media_paths(self, local_path: str, remote_path: Optional[str]) -> tuple[str, str]:
        device_id = str(getattr(self.firebase_client, "device_id", "device001"))
        filename = Path(remote_path).name if remote_path else Path(local_path).name
        if not filename.lower().endswith(".mp4"):
            filename = f"{Path(filename).stem}.mp4"
        stem = Path(filename).stem
        return f"videos/{device_id}/{filename}", f"thumbnails/{device_id}/{stem}.jpg"

    @staticmethod
    def _compress_video(src_path: str, dst_path: str) -> bool:
        cap = cv2.VideoCapture(src_path)
        if not cap.isOpened():
            return False
        try:
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = 12.0 if src_fps <= 1.0 else min(src_fps, 12.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if width <= 0 or height <= 0:
                return False

            max_width = 960
            if width > max_width:
                scale = max_width / float(width)
                out_w = max(2, int(width * scale))
                out_h = max(2, int(height * scale))
            else:
                out_w, out_h = width, height

            # Ensure even dimensions for broad MP4 encoder compatibility.
            out_w -= out_w % 2
            out_h -= out_h % 2
            if out_w <= 0 or out_h <= 0:
                return False

            writer = cv2.VideoWriter(dst_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
            if not writer.isOpened():
                return False
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    writer.write(frame)
            finally:
                writer.release()
        finally:
            cap.release()

        return os.path.exists(dst_path) and os.path.getsize(dst_path) > 0

    @staticmethod
    def _create_thumbnail(src_path: str, dst_path: str) -> bool:
        cap = cv2.VideoCapture(src_path)
        if not cap.isOpened():
            return False
        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_idx = max(0, int(frame_count * 0.2)) if frame_count > 1 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok or frame is None:
                return False

            success = cv2.imwrite(dst_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            return bool(success and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0)
        finally:
            cap.release()

    def _process_upload_task(
        self,
        local_path: str,
        remote_path: Optional[str],
        incident_doc_id: Optional[str],
        drain_mode: bool,
    ) -> None:
        video_remote, thumb_remote = self._remote_media_paths(local_path, remote_path)
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Clip not found: {local_path}")

        with tempfile.TemporaryDirectory(prefix="aibox_upload_") as tmp:
            compressed_path = str(Path(tmp) / f"{Path(local_path).stem}_compressed.mp4")
            thumb_path = str(Path(tmp) / f"{Path(local_path).stem}.jpg")

            upload_source = local_path
            compressed_ok = self._compress_video(local_path, compressed_path)
            if compressed_ok:
                upload_source = compressed_path
            else:
                msg = "Compression failed during drain, uploading original clip: %s" if drain_mode else "Compression failed, uploading original clip: %s"
                logger.warning(msg, local_path)

            video_url = self.firebase_client.upload_file(
                upload_source,
                remote_path=video_remote,
                content_type="video/mp4",
            )

            thumb_url = ""
            thumb_ok = self._create_thumbnail(upload_source, thumb_path)
            if thumb_ok:
                thumb_url = self.firebase_client.upload_file(
                    thumb_path,
                    remote_path=thumb_remote,
                    content_type="image/jpeg",
                )
            else:
                msg = "Thumbnail generation failed during drain for clip: %s" if drain_mode else "Thumbnail generation failed for clip: %s"
                logger.warning(msg, local_path)

        if incident_doc_id and hasattr(self.firebase_client, "update_incident_media"):
            self.firebase_client.update_incident_media(
                incident_doc_id=incident_doc_id,
                video_url=video_url,
                thumbnail_url=thumb_url,
            )

        if drain_mode:
            logger.info("Uploaded media (drain) | video=%s | thumbnail=%s", video_url, thumb_url or "n/a")
        else:
            logger.info("Uploaded media | video=%s | thumbnail=%s", video_url, thumb_url or "n/a")

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                local_path, remote_path, incident_doc_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process_upload_task(
                    local_path=local_path,
                    remote_path=remote_path,
                    incident_doc_id=incident_doc_id,
                    drain_mode=False,
                )
            except Exception as exc:  # pragma: no cover
                logger.exception("Upload failed: %s", exc)
        # Drain any remaining items queued before stop() was called.
        while True:
            try:
                local_path, remote_path, incident_doc_id = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                self._process_upload_task(
                    local_path=local_path,
                    remote_path=remote_path,
                    incident_doc_id=incident_doc_id,
                    drain_mode=True,
                )
            except Exception as exc:  # pragma: no cover
                logger.exception("Upload failed during drain: %s", exc)

