from __future__ import annotations

import tempfile
import time
import unittest
import importlib
from pathlib import Path
import sys

import cv2
import numpy as np

# Keep imports stable when tests are run directly from different working directories.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_upload_manager = importlib.import_module("cloud.upload_manager")
UploadManager = getattr(_upload_manager, "UploadManager")


class _FirebaseStub:
    def __init__(self) -> None:
        self.device_id = "device-test"
        self.uploads: list[tuple[str, str, str]] = []
        self.media_updates: list[tuple[str, str, str]] = []

    def upload_file(self, local_path: str, remote_path: str, content_type: str | None = None) -> str:
        self.uploads.append((local_path, remote_path, content_type or ""))
        return f"https://example.local/{remote_path}"

    def update_incident_media(
        self,
        incident_doc_id: str,
        video_url: str,
        thumbnail_url: str,
    ) -> None:
        self.media_updates.append((incident_doc_id, video_url, thumbnail_url))


class TestUploadManager(unittest.TestCase):
    def _make_clip(self, directory: Path) -> Path:
        clip = directory / "incident_cam-1.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
        self.assertTrue(writer.isOpened(), "VideoWriter failed in test setup")
        try:
            for i in range(24):
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.putText(frame, f"f{i}", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                writer.write(frame)
        finally:
            writer.release()
        self.assertTrue(clip.exists())
        self.assertGreater(clip.stat().st_size, 0)
        return clip

    def test_remote_media_paths_target_videos_and_thumbnails(self) -> None:
        manager = UploadManager(_FirebaseStub())
        video_remote, thumb_remote = manager._remote_media_paths("C:/tmp/incident.mp4", None)
        self.assertEqual(video_remote, "videos/device-test/incident.mp4")
        self.assertEqual(thumb_remote, "thumbnails/device-test/incident.jpg")

    def test_compress_and_thumbnail_helpers(self) -> None:
        manager = UploadManager(_FirebaseStub())
        with tempfile.TemporaryDirectory(prefix="aibox_upload_test_") as tmp:
            tmp_dir = Path(tmp)
            src = self._make_clip(tmp_dir)
            compressed = tmp_dir / "incident_compressed.mp4"
            thumb = tmp_dir / "incident.jpg"

            self.assertTrue(manager._compress_video(str(src), str(compressed)))
            self.assertTrue(compressed.exists())
            self.assertGreater(compressed.stat().st_size, 0)

            self.assertTrue(manager._create_thumbnail(str(compressed), str(thumb)))
            self.assertTrue(thumb.exists())
            self.assertGreater(thumb.stat().st_size, 0)

    def test_worker_uploads_both_video_and_thumbnail(self) -> None:
        firebase = _FirebaseStub()
        manager = UploadManager(firebase)

        with tempfile.TemporaryDirectory(prefix="aibox_upload_test_") as tmp:
            clip = self._make_clip(Path(tmp))
            manager.start()
            try:
                manager.enqueue(str(clip))
                deadline = time.time() + 4.0
                while time.time() < deadline and len(firebase.uploads) < 2:
                    time.sleep(0.05)
            finally:
                manager.stop()

        self.assertGreaterEqual(len(firebase.uploads), 2)
        remotes = [remote for _, remote, _ in firebase.uploads]
        self.assertTrue(any(path.startswith("videos/device-test/") for path in remotes))
        self.assertTrue(any(path.startswith("thumbnails/device-test/") for path in remotes))

    def test_worker_updates_incident_document_with_media_urls(self) -> None:
        firebase = _FirebaseStub()
        manager = UploadManager(firebase)

        with tempfile.TemporaryDirectory(prefix="aibox_upload_test_") as tmp:
            clip = self._make_clip(Path(tmp))
            manager.start()
            try:
                manager.enqueue(str(clip), incident_doc_id="incident-123")
                deadline = time.time() + 4.0
                while time.time() < deadline and not firebase.media_updates:
                    time.sleep(0.05)
            finally:
                manager.stop()

        self.assertEqual(len(firebase.media_updates), 1)
        incident_doc_id, video_url, thumb_url = firebase.media_updates[0]
        self.assertEqual(incident_doc_id, "incident-123")
        self.assertTrue(video_url.startswith("https://example.local/videos/device-test/"))
        if thumb_url:
            self.assertTrue(thumb_url.startswith("https://example.local/thumbnails/device-test/"))


if __name__ == "__main__":
    unittest.main()

