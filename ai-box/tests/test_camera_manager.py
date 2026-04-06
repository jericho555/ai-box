from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

# Keep imports stable when tests are run directly from different working directories.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

CameraManager = getattr(importlib.import_module("cameras.camera_manager"), "CameraManager")


class TestCameraManagerAuth(unittest.TestCase):
    def test_inject_credentials_into_rtsp_url_without_userinfo(self) -> None:
        manager = CameraManager(
            rtsp_urls=["rtsp://192.168.1.20:554/stream"],
            camera_username="admin",
            camera_password="pass123",
        )

        out = manager._inject_credentials("rtsp://192.168.1.20:554/stream")

        self.assertEqual(out, "rtsp://admin:pass123@192.168.1.20:554/stream")

    def test_preserves_existing_url_credentials(self) -> None:
        manager = CameraManager(
            rtsp_urls=["rtsp://admin:old@192.168.1.20:554/stream"],
            camera_username="newadmin",
            camera_password="newpass",
        )

        out = manager._inject_credentials("rtsp://admin:old@192.168.1.20:554/stream")

        self.assertEqual(out, "rtsp://admin:old@192.168.1.20:554/stream")

    def test_no_username_keeps_url_unchanged(self) -> None:
        manager = CameraManager(
            rtsp_urls=["rtsp://192.168.1.20:554/stream"],
            camera_username="",
            camera_password="",
        )

        out = manager._inject_credentials("rtsp://192.168.1.20:554/stream")

        self.assertEqual(out, "rtsp://192.168.1.20:554/stream")

    def test_set_credentials_updates_future_injection(self) -> None:
        manager = CameraManager(rtsp_urls=["rtsp://192.168.1.20:554/stream"])
        manager.set_credentials(camera_username="admin", camera_password="s3cr3t")

        out = manager._inject_credentials("rtsp://192.168.1.20:554/stream")

        self.assertEqual(out, "rtsp://admin:s3cr3t@192.168.1.20:554/stream")


if __name__ == "__main__":
    unittest.main()

