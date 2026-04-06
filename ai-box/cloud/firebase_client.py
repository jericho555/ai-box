from __future__ import annotations

import os
import importlib
from dataclasses import asdict
from typing import Any, Dict, Optional

get_logger = getattr(importlib.import_module("utils.logging"), "get_logger")

logger = get_logger(__name__)

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage
except Exception:  # pragma: no cover
    firebase_admin = None
    credentials = firestore = storage = None


class FirebaseClient:
    def __init__(self, enabled: bool, credential_path: str, storage_bucket: str, device_id: str) -> None:
        self.enabled = enabled and firebase_admin is not None
        self.device_id = device_id
        self._db = None
        self._bucket = None
        if self.enabled:
            self._init_app(credential_path, storage_bucket)
        else:
            logger.warning("Firebase disabled or firebase-admin not installed.")

    def _init_app(self, credential_path: str, storage_bucket: str) -> None:
        if not os.path.exists(credential_path):
            logger.warning("Firebase credential file not found: %s", credential_path)
            self.enabled = False
            return
        try:
            firebase_admin.get_app()
        except ValueError:
            cred = credentials.Certificate(credential_path)
            firebase_admin.initialize_app(cred, {"storageBucket": storage_bucket})
        self._db = firestore.client()
        self._bucket = storage.bucket()

    def log_event(self, event: Any) -> Optional[str]:
        if not self.enabled or self._db is None:
            logger.info("Event (dry-run): %s", event)
            return None
        payload = asdict(event) if hasattr(event, "__dataclass_fields__") else dict(event)
        # Canonicalize device and user IDs
        payload["deviceId"] = self.device_id
        if "user_id" in payload:
            payload["userId"] = payload["user_id"]
        # Canonicalize alert type
        payload["alertType"] = str(
            payload.get("alertType")
            or payload.get("alerttype")
            or payload.get("alert_type")
            or payload.get("reason", "shoplifting")
        )
        # Canonicalize video and thumbnail URLs
        payload["videoUrl"] = str(
            payload.get("videoUrl")
            or payload.get("video_url")
            or payload.get("video_path")
            or ""
        )
        payload["thumbnailUrl"] = str(
            payload.get("thumbnailUrl")
            or payload.get("thumbnail_url")
            or payload.get("thumbnail_path")
            or ""
        )
        # Canonicalize other fields
        payload["targetUserIds"] = self.list_linked_user_ids()
        payload["media_status"] = payload.get("media_status", "pending")
        payload["category"] = payload.get("category", "shoplifting")
        payload["confidence"] = float(payload.get("score", 0.0))
        payload["isViewed"] = payload.get("isViewed", False)
        payload["label"] = str(payload.get("level", "SUSPICIOUS"))
        payload["location"] = payload.get("location", "")
        payload["severity"] = str(payload.get("level", "SUSPICIOUS"))
        payload["standing"] = payload.get("standing", "")
        payload["status"] = payload.get("status", "open")
        # Remove all legacy/duplicate keys
        for key in [
            "device_id", "user_id", "alerttype", "alert_type", "video_url", "video_path",
            "thumbnail_url", "thumbnail_path", "score", "level", "reason"
        ]:
            payload.pop(key, None)
        # Ensure only canonical keys remain
        payload = {k: v for k, v in payload.items() if k in {
            "deviceId", "userId", "alertType", "videoUrl", "thumbnailUrl", "targetUserIds",
            "media_status", "category", "confidence", "isViewed", "label", "location",
            "severity", "standing", "status"
        }}
        try:
            # Firestore structure: devices/{deviceId}/alerts/{alertId}
            _write_time, doc_ref = self._db.collection("devices").document(self.device_id).collection("alerts").add(payload)
            return getattr(doc_ref, "id", None)
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to log event to Firestore: %s", exc)
            return None

    def list_linked_user_ids(self) -> list[str]:
        """Resolve users linked to this device for alert fan-out targeting."""
        if not self.enabled or self._db is None:
            return []

        linked: set[str] = set()
        device_ref = self._db.collection("devices").document(self.device_id)
        try:
            device_doc = device_ref.get()
            if device_doc.exists:
                owner_id = str((device_doc.to_dict() or {}).get("ownerId", "")).strip()
                if owner_id:
                    linked.add(owner_id)

            # Canonical membership path for shared access.
            for member_doc in device_ref.collection("members").stream():
                data = member_doc.to_dict() or {}
                status = str(data.get("status", "active")).strip().lower()
                if status and status not in {"active", "accepted"}:
                    continue
                linked.add(str(member_doc.id))

            # Backward-compatible fallback from users/{userId}/devices/{deviceId}.
            for user_doc in self._db.collection("users").stream():
                link_doc = user_doc.reference.collection("devices").document(self.device_id).get()
                if link_doc.exists:
                    status = str((link_doc.to_dict() or {}).get("status", "active")).strip().lower()
                    if status in {"", "active", "accepted"}:
                        linked.add(str(user_doc.id))
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to resolve linked users for device %s: %s", self.device_id, exc)

        return sorted(user_id for user_id in linked if user_id)

    def update_incident_media(
        self,
        incident_doc_id: str,
        video_url: str,
        thumbnail_url: str,
    ) -> None:
        if not incident_doc_id:
            return
        if not self.enabled or self._db is None:
            logger.info(
                "Incident media update skipped (dry-run): id=%s video=%s thumbnail=%s",
                incident_doc_id,
                video_url,
                thumbnail_url,
            )
            return

        payload = {
            "media_status": "ready" if video_url else "partial",
            "videoUrl": video_url,
            "thumbnailUrl": thumbnail_url,
        }
        try:
            self._db.collection("devices").document(self.device_id).collection("alerts").document(incident_doc_id).update(payload)
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to update incident media for %s: %s", incident_doc_id, exc)

    def upload_file(self, local_path: str, remote_path: str, content_type: Optional[str] = None) -> str:
        if not self.enabled or self._bucket is None:
            logger.info("Upload skipped (dry-run): %s -> %s", local_path, remote_path)
            return local_path
        blob = self._bucket.blob(remote_path)
        blob.upload_from_filename(local_path)
        if content_type:
            try:
                blob.content_type = content_type
                blob.patch()
            except Exception:
                # Content-type patch is best-effort.
                pass
        try:
            blob.make_public()
            return blob.public_url
        except Exception:  # pragma: no cover - uniform-bucket-level access may block ACLs
            return blob.generate_signed_url(expiration=3600)

    def upload_video(self, local_path: str, remote_path: Optional[str] = None) -> str:
        remote = remote_path or f"incidents/{self.device_id}/{os.path.basename(local_path)}"
        return self.upload_file(local_path=local_path, remote_path=remote, content_type="video/mp4")

    def get_device_owner_id(self) -> Optional[str]:
        """Return the ``ownerId`` stored on the device Firestore document.

        This is the UID of the first user who linked the device in the mobile
        app.  Only this user is allowed to modify device settings.
        """
        if not self.enabled or self._db is None:
            return None
        try:
            device_doc = self._db.collection("devices").document(self.device_id).get()
            if device_doc.exists:
                owner_id = str((device_doc.to_dict() or {}).get("ownerId", "")).strip()
                return owner_id or None
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to fetch device owner id: %s", exc)
        return None

    def _extract_config_data(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Return the config sub-dict from a settings document, or the raw dict."""
        if isinstance(raw.get("config"), dict):
            return raw.get("config") or {}
        return {k: v for k, v in raw.items() if k not in {"linkedAt", "updatedBy", "updatedAt"}}

    def _is_authored_by_owner(self, raw: Dict[str, Any]) -> bool:
        """Return True when the settings doc was written by the device owner.

        The check is skipped (returns True) when *no* ``updatedBy`` field is
        present so that legacy / bootstrapped documents are not rejected.
        """
        updated_by = str(raw.get("updatedBy", "")).strip()
        if not updated_by:
            # No author stamp — allow (backward-compatible with bootstrapped docs).
            return True
        owner_id = self.get_device_owner_id()
        if owner_id and updated_by != owner_id:
            logger.warning(
                "Device %s: ignoring settings update authored by non-owner uid=%s (owner=%s). "
                "Only the device owner can change settings.",
                self.device_id,
                updated_by,
                owner_id,
            )
            return False
        return True

    def fetch_device_config(self, owner_only: bool = True) -> Dict[str, Any]:
        """Fetch cloud device config, optionally restricting to owner-authored changes.

        Args:
            owner_only: When ``True`` (default) the config is only returned when
                the settings document's ``updatedBy`` field matches the device's
                ``ownerId``.  Shared / linked users cannot modify settings.
                Set to ``False`` only in trusted administrative contexts.
        """
        if not self.enabled or self._db is None:
            return {}
        try:
            # Preferred path for this project schema.
            settings_collection = self._db.collection("devices").document(self.device_id).collection("settings")

            # First, try the common fixed config id.
            config_snapshot = settings_collection.document("config").get()
            if config_snapshot.exists:
                raw = config_snapshot.to_dict() or {}
                if owner_only and not self._is_authored_by_owner(raw):
                    return {}
                return self._extract_config_data(raw)

            # Otherwise, read the most recently linked settings document.
            QueryClass = getattr(firestore, "Query", None)
            if QueryClass is not None:
                query = settings_collection.order_by("linkedAt", direction=QueryClass.DESCENDING).limit(1).get()
            else:
                query = []
            if query:
                raw = query[0].to_dict() or {}
                if owner_only and not self._is_authored_by_owner(raw):
                    return {}
                return self._extract_config_data(raw)
            return {}
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to fetch device config: %s", exc)
            return {}

    def write_settings_runtime_status(self, status: Dict[str, Any]) -> None:
        if not self.enabled or self._db is None:
            logger.info("Runtime settings status skipped (dry-run): %s", status)
            return
        payload = dict(status)
        SERVER_TIMESTAMP = getattr(firestore, "SERVER_TIMESTAMP", None)
        if SERVER_TIMESTAMP is not None:
            payload["serverUpdatedAt"] = SERVER_TIMESTAMP
        try:
            (
                self._db.collection("devices")
                .document(self.device_id)
                .collection("settings_runtime")
                .document("status")
                .set(payload, merge=True)
            )
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to write runtime settings status: %s", exc)

    # ── Ownership transfer / recovery ────────────────────────────────────────

    def remove_all_members(self, requester_uid: str) -> bool:
        """Remove every shared/linked member from the device.

        **Only the device owner** may call this.  It must be called before
        :py:meth:`release_ownership` so the device is left in a clean,
        member-free state ready to be re-claimed.

        Returns:
            ``True`` when all members were removed, ``False`` when the caller
            is not the owner, Firebase is disabled, or an error occurred.
        """
        if not self.enabled or self._db is None:
            return False
        owner_id = self.get_device_owner_id()
        if owner_id != requester_uid:
            logger.warning(
                "Device %s: remove_all_members rejected — caller uid=%s is not the owner (owner=%s).",
                self.device_id, requester_uid, owner_id,
            )
            return False
        try:
            members_ref = (
                self._db.collection("devices")
                .document(self.device_id)
                .collection("members")
            )
            for doc in members_ref.stream():
                doc.reference.delete()
            logger.info(
                "Device %s: all members removed by owner uid=%s.",
                self.device_id, requester_uid,
            )
            return True
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to remove members for device %s: %s", self.device_id, exc)
            return False

    def release_ownership(self, requester_uid: str) -> bool:
        """Clear ``ownerId`` so the device can be re-claimed by a new owner.

        Prerequisites
        -------------
        - The caller **must** be the current owner.
        - All linked members **must** already be removed — call
          :py:meth:`remove_all_members` first.  The method refuses while any
          member document still exists to prevent an owner-less-but-shared state.

        Returns:
            ``True`` when ownership was released, ``False`` otherwise.
        """
        if not self.enabled or self._db is None:
            return False
        owner_id = self.get_device_owner_id()
        if owner_id != requester_uid:
            logger.warning(
                "Device %s: release_ownership rejected — caller uid=%s is not the owner (owner=%s).",
                self.device_id, requester_uid, owner_id,
            )
            return False
        try:
            members_ref = (
                self._db.collection("devices")
                .document(self.device_id)
                .collection("members")
            )
            remaining = list(members_ref.limit(1).stream())
            if remaining:
                logger.warning(
                    "Device %s: release_ownership refused — member(s) still linked. "
                    "Call remove_all_members() first.",
                    self.device_id,
                )
                return False
            # Clear ownerId — DELETE_FIELD when available, empty string otherwise.
            DELETE_FIELD = getattr(firestore, "DELETE_FIELD", None)
            clear_value = DELETE_FIELD if DELETE_FIELD is not None else ""
            self._db.collection("devices").document(self.device_id).update(
                {"ownerId": clear_value}
            )
            logger.info(
                "Device %s: ownership released by uid=%s.", self.device_id, requester_uid,
            )
            return True
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to release ownership for device %s: %s", self.device_id, exc)
            return False

    def claim_ownership(self, requester_uid: str) -> bool:
        """Claim ownership of an unclaimed device.

        The device must have **no current owner** and **no linked members**.
        This is the entry-point for both initial provisioning and
        post-transfer re-claiming by the new owner.

        Transfer / recovery flow
        ------------------------
        1. Current owner calls :py:meth:`remove_all_members`.
        2. Current owner calls :py:meth:`release_ownership`.
        3. New / recovering owner calls :py:meth:`claim_ownership`.

        Returns:
            ``True`` when the claim succeeded, ``False`` when the device
            already has an owner, still has linked members, or an error occurred.
        """
        if not self.enabled or self._db is None:
            return False
        try:
            existing_owner = self.get_device_owner_id()
            if existing_owner:
                logger.warning(
                    "Device %s: claim_ownership rejected — device already has owner uid=%s.",
                    self.device_id, existing_owner,
                )
                return False
            members_ref = (
                self._db.collection("devices")
                .document(self.device_id)
                .collection("members")
            )
            remaining = list(members_ref.limit(1).stream())
            if remaining:
                logger.warning(
                    "Device %s: claim_ownership rejected — member(s) still linked. "
                    "All members must be removed before ownership can be claimed.",
                    self.device_id,
                )
                return False
            self._db.collection("devices").document(self.device_id).set(
                {"ownerId": requester_uid}, merge=True
            )
            logger.info(
                "Device %s: ownership claimed by uid=%s.", self.device_id, requester_uid,
            )
            return True
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to claim ownership for device %s: %s", self.device_id, exc)
            return False

    @property
    def db(self):
        return self._db

