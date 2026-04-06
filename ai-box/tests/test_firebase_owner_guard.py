"""Tests for the device-settings owner-only guard.

Verifies that:
  - Only the device owner's settings updates are applied.
  - Shared/linked-user updates are silently discarded.
  - Absence of ``updatedBy`` is treated as backward-compatible (allowed).
  - ConfigListener passes owner_only to fetch_device_config.
"""
from __future__ import annotations

import sys
import importlib
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FirebaseClient = getattr(importlib.import_module("cloud.firebase_client"), "FirebaseClient")
ConfigListener = getattr(importlib.import_module("cloud.config_listener"), "ConfigListener")


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_client(owner_id: str = "owner-uid") -> FirebaseClient:
    """Return a FirebaseClient whose Firestore DB is fully mocked."""
    client = FirebaseClient.__new__(FirebaseClient)
    client.enabled = True
    client.device_id = "device001"

    # Mock DB
    db = MagicMock()
    client._db = db

    # devices/{deviceId} → { ownerId: owner_id }
    device_doc = MagicMock()
    device_doc.exists = True
    device_doc.to_dict.return_value = {"ownerId": owner_id}
    db.collection.return_value.document.return_value.get.return_value = device_doc

    return client


def _settings_snapshot(data: dict) -> MagicMock:
    snap = MagicMock()
    snap.exists = True
    snap.to_dict.return_value = data
    return snap


# ── FirebaseClient._is_authored_by_owner ─────────────────────────────────────


class TestIsAuthoredByOwner(unittest.TestCase):
    def setUp(self) -> None:
        self.client = _make_client(owner_id="owner-uid")

    def test_no_updated_by_is_allowed_for_backward_compat(self) -> None:
        # Documents without updatedBy (bootstrapped / legacy) must be accepted.
        self.assertTrue(self.client._is_authored_by_owner({"config": {}}))

    def test_owner_authored_doc_is_allowed(self) -> None:
        self.assertTrue(
            self.client._is_authored_by_owner({"config": {}, "updatedBy": "owner-uid"})
        )

    def test_shared_user_authored_doc_is_rejected(self) -> None:
        self.assertFalse(
            self.client._is_authored_by_owner({"config": {}, "updatedBy": "shared-user-uid"})
        )

    def test_rejection_logs_warning(self) -> None:
        with self.assertLogs("cloud.firebase_client", level="WARNING") as log:
            self.client._is_authored_by_owner({"config": {}, "updatedBy": "shared-user-uid"})
        self.assertTrue(any("non-owner" in line for line in log.output))


# ── FirebaseClient.fetch_device_config ───────────────────────────────────────


class TestFetchDeviceConfigOwnerGuard(unittest.TestCase):
    def _make_client_with_settings(self, settings_data: dict) -> FirebaseClient:
        client = _make_client(owner_id="owner-uid")

        settings_snap = _settings_snapshot(settings_data)
        # Simulate: settings collection → document("config").get() → snapshot
        (
            client._db.collection.return_value
            .document.return_value
            .collection.return_value
            .document.return_value
            .get.return_value
        ) = settings_snap

        return client

    def test_returns_config_when_authored_by_owner(self) -> None:
        client = self._make_client_with_settings({
            "config": {"alert_enabled": True},
            "updatedBy": "owner-uid",
        })
        result = client.fetch_device_config(owner_only=True)
        self.assertEqual(result, {"alert_enabled": True})

    def test_returns_empty_when_authored_by_shared_user(self) -> None:
        client = self._make_client_with_settings({
            "config": {"alert_enabled": False},
            "updatedBy": "shared-user-uid",
        })
        with self.assertLogs("cloud.firebase_client", level="WARNING"):
            result = client.fetch_device_config(owner_only=True)
        self.assertEqual(result, {})

    def test_returns_config_when_no_updated_by_field(self) -> None:
        """Legacy/bootstrapped documents without updatedBy must still be accepted."""
        client = self._make_client_with_settings({
            "config": {"alert_enabled": True},
        })
        result = client.fetch_device_config(owner_only=True)
        self.assertEqual(result, {"alert_enabled": True})

    def test_owner_only_false_bypasses_guard(self) -> None:
        """Administrative callers can opt out of the ownership check."""
        client = self._make_client_with_settings({
            "config": {"alert_enabled": False},
            "updatedBy": "shared-user-uid",
        })
        # No warning should be emitted, and config is returned as-is.
        result = client.fetch_device_config(owner_only=False)
        self.assertEqual(result, {"alert_enabled": False})


# ── ConfigListener ownership wiring ──────────────────────────────────────────


class TestConfigListenerOwnerWiring(unittest.TestCase):
    def test_owner_only_true_is_default(self) -> None:
        fc = MagicMock()
        listener = ConfigListener(firebase_client=fc, poll_interval_seconds=60)
        self.assertTrue(listener.owner_only)

    def test_owner_only_can_be_disabled(self) -> None:
        fc = MagicMock()
        listener = ConfigListener(firebase_client=fc, owner_only=False)
        self.assertFalse(listener.owner_only)

    def test_poll_passes_owner_only_to_fetch(self) -> None:
        """The polling loop must forward owner_only to fetch_device_config."""
        fc = MagicMock()
        # First poll returns new config, second returns same (no-op).
        fc.fetch_device_config.return_value = {"alert_enabled": True}

        listener = ConfigListener(firebase_client=fc, poll_interval_seconds=999, owner_only=True)
        listener._latest = {}

        called_with = {}

        def on_update(cfg: dict) -> None:
            called_with.update(cfg)
            listener._stop_event.set()  # stop after first update

        with patch("time.sleep", return_value=None):
            listener.start(on_update)
            listener._thread.join(timeout=2.0)

        # Ensure fetch_device_config was called with owner_only=True.
        fc.fetch_device_config.assert_called_with(owner_only=True)
        self.assertTrue(called_with.get("alert_enabled"))


# ── get_device_owner_id ───────────────────────────────────────────────────────


class TestGetDeviceOwnerId(unittest.TestCase):
    def test_returns_owner_id_from_firestore(self) -> None:
        client = _make_client(owner_id="owner-uid")
        self.assertEqual(client.get_device_owner_id(), "owner-uid")

    def test_returns_none_when_device_doc_missing(self) -> None:
        client = _make_client()
        device_doc = MagicMock()
        device_doc.exists = False
        client._db.collection.return_value.document.return_value.get.return_value = device_doc
        self.assertIsNone(client.get_device_owner_id())

    def test_returns_none_when_firebase_disabled(self) -> None:
        client = FirebaseClient.__new__(FirebaseClient)
        client.enabled = False
        client._db = None
        client.device_id = "device001"
        self.assertIsNone(client.get_device_owner_id())


# ── Helpers for ownership-transfer tests ─────────────────────────────────────


def _make_transfer_client(
    owner_id: str = "owner-uid",
    member_ids: list | None = None,
) -> FirebaseClient:
    """Return a FirebaseClient pre-wired with an owner and optional members."""
    client = FirebaseClient.__new__(FirebaseClient)
    client.enabled = True
    client.device_id = "device001"

    db = MagicMock()
    client._db = db

    # Device document
    device_doc = MagicMock()
    device_doc.exists = bool(owner_id)
    device_doc.to_dict.return_value = {"ownerId": owner_id} if owner_id else {}

    # Member documents
    member_docs = []
    for uid in (member_ids or []):
        m = MagicMock()
        m.id = uid
        m.to_dict.return_value = {"status": "active"}
        member_docs.append(m)

    device_ref = MagicMock()
    device_ref.get.return_value = device_doc

    members_col = MagicMock()
    members_col.stream.return_value = iter(list(member_docs))
    members_col.limit.return_value.stream.return_value = iter(list(member_docs[:1]))

    device_ref.collection.return_value = members_col
    db.collection.return_value.document.return_value = device_ref

    return client


# ── Ownership transfer & recovery ────────────────────────────────────────────


class TestOwnershipTransfer(unittest.TestCase):
    # ── remove_all_members ───────────────────────────────────────────────────

    def test_remove_all_members_by_owner_succeeds(self) -> None:
        client = _make_transfer_client(owner_id="owner-uid", member_ids=["user-a", "user-b"])
        self.assertTrue(client.remove_all_members("owner-uid"))

    def test_remove_all_members_deletes_each_member(self) -> None:
        member_docs = []
        for uid in ["user-a", "user-b"]:
            m = MagicMock()
            m.id = uid
            member_docs.append(m)

        client = _make_transfer_client(owner_id="owner-uid")
        members_col = client._db.collection.return_value.document.return_value.collection.return_value
        members_col.stream.return_value = iter(list(member_docs))

        client.remove_all_members("owner-uid")
        for doc in member_docs:
            doc.reference.delete.assert_called_once()

    def test_remove_all_members_by_non_owner_fails(self) -> None:
        client = _make_transfer_client(owner_id="owner-uid", member_ids=["user-a"])
        with self.assertLogs("cloud.firebase_client", level="WARNING") as log:
            result = client.remove_all_members("stranger-uid")
        self.assertFalse(result)
        self.assertTrue(any("not the owner" in line for line in log.output))

    def test_remove_all_members_disabled_client_returns_false(self) -> None:
        client = FirebaseClient.__new__(FirebaseClient)
        client.enabled = False
        client._db = None
        client.device_id = "device001"
        self.assertFalse(client.remove_all_members("owner-uid"))

    # ── release_ownership ────────────────────────────────────────────────────

    def test_release_ownership_by_owner_with_no_members_succeeds(self) -> None:
        client = _make_transfer_client(owner_id="owner-uid", member_ids=[])
        self.assertTrue(client.release_ownership("owner-uid"))

    def test_release_ownership_calls_update_on_device_doc(self) -> None:
        client = _make_transfer_client(owner_id="owner-uid", member_ids=[])
        client.release_ownership("owner-uid")
        device_ref = client._db.collection.return_value.document.return_value
        device_ref.update.assert_called_once()
        call_args = device_ref.update.call_args[0][0]
        self.assertIn("ownerId", call_args)

    def test_release_ownership_refused_when_members_remain(self) -> None:
        client = _make_transfer_client(owner_id="owner-uid", member_ids=["user-a"])
        with self.assertLogs("cloud.firebase_client", level="WARNING") as log:
            result = client.release_ownership("owner-uid")
        self.assertFalse(result)
        self.assertTrue(any("remove_all_members" in line for line in log.output))

    def test_release_ownership_by_non_owner_fails(self) -> None:
        client = _make_transfer_client(owner_id="owner-uid", member_ids=[])
        with self.assertLogs("cloud.firebase_client", level="WARNING") as log:
            result = client.release_ownership("stranger-uid")
        self.assertFalse(result)
        self.assertTrue(any("not the owner" in line for line in log.output))

    # ── claim_ownership ──────────────────────────────────────────────────────

    def test_claim_ownership_on_unclaimed_device_succeeds(self) -> None:
        client = _make_transfer_client(owner_id="", member_ids=[])
        self.assertTrue(client.claim_ownership("new-owner-uid"))

    def test_claim_ownership_calls_set_on_device_doc(self) -> None:
        client = _make_transfer_client(owner_id="", member_ids=[])
        client.claim_ownership("new-owner-uid")
        device_ref = client._db.collection.return_value.document.return_value
        device_ref.set.assert_called_once_with({"ownerId": "new-owner-uid"}, merge=True)

    def test_claim_ownership_rejected_when_already_owned(self) -> None:
        client = _make_transfer_client(owner_id="current-owner-uid", member_ids=[])
        with self.assertLogs("cloud.firebase_client", level="WARNING") as log:
            result = client.claim_ownership("new-owner-uid")
        self.assertFalse(result)
        self.assertTrue(any("already has owner" in line for line in log.output))

    def test_claim_ownership_rejected_when_members_remain(self) -> None:
        client = _make_transfer_client(owner_id="", member_ids=["lingering-user"])
        with self.assertLogs("cloud.firebase_client", level="WARNING") as log:
            result = client.claim_ownership("new-owner-uid")
        self.assertFalse(result)
        self.assertTrue(any("member" in line.lower() for line in log.output))

    # ── Full transfer flow ───────────────────────────────────────────────────

    def test_full_transfer_flow(self) -> None:
        """Owner removes members → releases ownership → new owner claims device."""
        client = _make_transfer_client(owner_id="alice-uid", member_ids=["bob-uid"])

        # Step 1: alice removes all members.
        self.assertTrue(client.remove_all_members("alice-uid"))

        # Step 2: reconfigure mock so members are now gone, then alice releases.
        members_col = client._db.collection.return_value.document.return_value.collection.return_value
        members_col.stream.return_value = iter([])
        members_col.limit.return_value.stream.return_value = iter([])
        self.assertTrue(client.release_ownership("alice-uid"))

        # Step 3: device has no ownerId — charlie claims it.
        device_ref = client._db.collection.return_value.document.return_value
        device_ref.get.return_value.to_dict.return_value = {}
        self.assertTrue(client.claim_ownership("charlie-uid"))
        device_ref.set.assert_called_once_with({"ownerId": "charlie-uid"}, merge=True)

    def test_recovery_blocked_if_members_not_removed_first(self) -> None:
        """release_ownership must fail when members are still linked."""
        client = _make_transfer_client(owner_id="alice-uid", member_ids=["bob-uid"])
        with self.assertLogs("cloud.firebase_client", level="WARNING"):
            result = client.release_ownership("alice-uid")
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()

