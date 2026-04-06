from __future__ import annotations

import py_compile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AIBOX = ROOT / "ai-box"


class TestEntrypoints(unittest.TestCase):
    def test_canonical_app_entrypoints_exist(self) -> None:
        candidates = [
            AIBOX / "apps" / "realtime_detector.py",
            AIBOX / "apps" / "realtime_detector_alt.py",
            AIBOX / "apps" / "offline_video_detector.py",
        ]

        for path in candidates:
            self.assertTrue(path.exists(), f"Missing app entrypoint: {path}")

    def test_canonical_app_modules_compile(self) -> None:
        candidates = [
            AIBOX / "apps" / "realtime_detector.py",
            AIBOX / "apps" / "realtime_detector_alt.py",
            AIBOX / "apps" / "offline_video_detector.py",
            AIBOX / "scripts" / "start_ai_box.py",
        ]

        for path in candidates:
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()
