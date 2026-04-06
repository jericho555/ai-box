from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FirebaseClient = getattr(importlib.import_module("cloud.firebase_client"), "FirebaseClient")


class TestFirebaseAlertPayload(unittest.TestCase):
    def _make_client(self) -> FirebaseClient:
        client = FirebaseClient.__new__(FirebaseClient)
        client.enabled = True
        client.device_id = "device001"
        client.list_linked_user_ids = MagicMock(return_value=["owner-uid"])

        db = MagicMock()
        client._db = db

        add_ref = MagicMock()
        add_ref.id = "alert-123"
        db.collection.return_value.document.return_value.collection.return_value.add.return_value = (None, add_ref)
        return client

    def test_log_event_removes_legacy_alert_type_keys(self) -> None:
        client = self._make_client()

        doc_id = client.log_event(
            {
                "alerttype": "legacy-lowercase",
                "alert_type": "legacy_snake",
                "reason": "shoplifting",
            }
        )

        self.assertEqual(doc_id, "alert-123")
        add_call = (
            client._db.collection.return_value
            .document.return_value
            .collection.return_value
            .add.call_args
        )
        payload = add_call[0][0]

        self.assertEqual(payload.get("alertType"), "legacy-lowercase")
        self.assertNotIn("alert_type", payload)
        self.assertNotIn("alerttype", payload)

    def test_log_event_canonicalizes_media_and_id_fields(self) -> None:
        client = self._make_client()

        doc_id = client.log_event(
            {
                "device_id": "legacy-device",
                "user_id": "user-123",
                "video_path": "legacy-video.mp4",
                "thumbnail_url": "legacy-thumb.jpg",
            }
        )

        self.assertEqual(doc_id, "alert-123")
        payload = (
            client._db.collection.return_value
            .document.return_value
            .collection.return_value
            .add.call_args[0][0]
        )
        self.assertEqual(payload.get("deviceId"), "device001")
        self.assertEqual(payload.get("userId"), "user-123")
        self.assertEqual(payload.get("videoUrl"), "legacy-video.mp4")
        self.assertEqual(payload.get("thumbnailUrl"), "legacy-thumb.jpg")
        self.assertNotIn("device_id", payload)
        self.assertNotIn("user_id", payload)
        self.assertNotIn("video_path", payload)
        self.assertNotIn("video_url", payload)
        self.assertNotIn("thumbnail_path", payload)
        self.assertNotIn("thumbnail_url", payload)


if __name__ == "__main__":
    unittest.main()

