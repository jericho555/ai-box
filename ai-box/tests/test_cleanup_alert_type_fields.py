from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_cleanup = importlib.import_module("scripts.cleanup_alert_type_fields")
build_alert_type_update = getattr(_cleanup, "build_alert_type_update")
cleanup_alert_type_fields = getattr(_cleanup, "cleanup_alert_type_fields")


class TestBuildAlertTypeUpdate(unittest.TestCase):
    def test_prefers_existing_canonical_alert_type(self) -> None:
        update, changed = build_alert_type_update(
            {
                "alertType": "shoplifting",
                "alerttype": "legacy1",
                "alert_type": "legacy2",
            }
        )
        self.assertTrue(changed)
        self.assertNotIn("alertType", update)
        self.assertIn("alerttype", update)
        self.assertIn("alert_type", update)

    def test_backfills_alert_type_from_legacy(self) -> None:
        update, changed = build_alert_type_update({"alert_type": "shoplifting"})
        self.assertTrue(changed)
        self.assertEqual(update.get("alertType"), "shoplifting")
        self.assertIn("alert_type", update)

    def test_no_change_when_only_canonical_present(self) -> None:
        update, changed = build_alert_type_update({"alertType": "shoplifting"})
        self.assertFalse(changed)
        self.assertEqual(update, {})

    def test_backfills_canonical_media_and_ids(self) -> None:
        update, changed = build_alert_type_update(
            {
                "video_url": "https://x/video.mp4",
                "thumbnail_path": "https://x/thumb.jpg",
                "device_id": "device-1",
                "user_id": "user-1",
            }
        )
        self.assertTrue(changed)
        self.assertEqual(update.get("videoUrl"), "https://x/video.mp4")
        self.assertEqual(update.get("thumbnailUrl"), "https://x/thumb.jpg")
        self.assertEqual(update.get("deviceId"), "device-1")
        self.assertEqual(update.get("userId"), "user-1")
        self.assertIn("video_url", update)
        self.assertIn("thumbnail_path", update)
        self.assertIn("device_id", update)
        self.assertIn("user_id", update)


class TestCleanupAlertTypeFields(unittest.TestCase):
    def _doc(self, data: dict) -> MagicMock:
        d = MagicMock()
        d.to_dict.return_value = data
        return d

    def test_dry_run_does_not_write(self) -> None:
        db = MagicMock()
        docs = [self._doc({"alert_type": "shoplifting"}), self._doc({"alertType": "shoplifting"})]
        db.collection_group.return_value.stream.return_value = iter(docs)
        db.collection.return_value.stream.return_value = iter([])

        stats = cleanup_alert_type_fields(db, apply=False, include_legacy_root=False)

        self.assertEqual(stats["scanned"], 2)
        self.assertEqual(stats["changed"], 1)
        self.assertEqual(stats["written"], 0)
        docs[0].reference.update.assert_not_called()

    def test_apply_writes_changed_docs(self) -> None:
        db = MagicMock()
        docs = [self._doc({"alerttype": "shoplifting"}), self._doc({"alertType": "shoplifting"})]
        db.collection_group.return_value.stream.return_value = iter(docs)
        db.collection.return_value.stream.return_value = iter([])

        stats = cleanup_alert_type_fields(db, apply=True, include_legacy_root=False)

        self.assertEqual(stats["scanned"], 2)
        self.assertEqual(stats["changed"], 1)
        self.assertEqual(stats["written"], 1)
        docs[0].reference.update.assert_called_once()

    def test_apply_removes_legacy_media_path_fields(self) -> None:
        db = MagicMock()
        docs = [self._doc({"video_path": "legacy.mp4", "thumbnail_url": "legacy.jpg"})]
        db.collection_group.return_value.stream.return_value = iter(docs)
        db.collection.return_value.stream.return_value = iter([])

        stats = cleanup_alert_type_fields(db, apply=True, include_legacy_root=False)

        self.assertEqual(stats["changed"], 1)
        update_payload = docs[0].reference.update.call_args[0][0]
        self.assertEqual(update_payload.get("videoUrl"), "legacy.mp4")
        self.assertEqual(update_payload.get("thumbnailUrl"), "legacy.jpg")
        self.assertIn("video_path", update_payload)
        self.assertIn("thumbnail_url", update_payload)


if __name__ == "__main__":
    unittest.main()

