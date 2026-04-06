"""Legacy helper for listening to Firestore device settings.

Use with explicit initialization to avoid accidental listeners in imports.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import firebase_admin
from firebase_admin import credentials, firestore


def _init_db(credential_path: str):
    if not firebase_admin._apps:
        cred = credentials.Certificate(credential_path)
        firebase_admin.initialize_app(cred)
    return firestore.client()


class DeviceSettings:
    def __init__(self, device_id: str, credential_path: str, config_id: str = "config") -> None:
        self.device_id = device_id
        self.config_id = config_id
        self.settings: Dict[str, Any] = {}
        self._db = _init_db(credential_path)
        self._watch = None

    def start_listener(self) -> None:
        doc_ref = self._db.collection("devices").document(self.device_id).collection("settings").document(self.config_id)
        self._watch = doc_ref.on_snapshot(self._on_snapshot)
        print(f"Listening for device settings for device: {self.device_id}")

    def stop_listener(self) -> None:
        if self._watch is not None:
            self._watch.unsubscribe()
            self._watch = None

    def _on_snapshot(self, doc_snapshot, changes, read_time) -> None:
        for doc in doc_snapshot:
            payload = doc.to_dict() or {}
            self.settings = payload.get("config") if isinstance(payload.get("config"), dict) else payload
            print("Settings updated")

    def get(self, key: str, default: Optional[Any] = None):
        return self.settings.get(key, default)

    def all(self) -> Dict[str, Any]:
        return dict(self.settings)
