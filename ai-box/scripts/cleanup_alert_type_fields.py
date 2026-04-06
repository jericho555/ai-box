from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import firebase_admin
from firebase_admin import credentials, firestore

DELETE_FIELD = getattr(firestore, "DELETE_FIELD", object())


def init_db(credential_path: Path):
    if not credential_path.exists():
        raise FileNotFoundError(f"Firebase credential file not found: {credential_path}")
    if not firebase_admin._apps:
        cred = credentials.Certificate(str(credential_path))
        firebase_admin.initialize_app(cred)
    return firestore.client()


def build_alert_type_update(data: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Return (update_payload, changed) for one alert document."""
    payload: Dict[str, Any] = {}
    canonical = data.get("alertType")
    if canonical in (None, ""):
        canonical = data.get("alerttype")
    if canonical in (None, ""):
        canonical = data.get("alert_type")

    changed = False
    if canonical not in (None, ""):
        canonical_str = str(canonical)
        if data.get("alertType") != canonical_str:
            payload["alertType"] = canonical_str
            changed = True

    canonical_video = data.get("videoUrl") or data.get("video_url") or data.get("video_path")
    if canonical_video not in (None, ""):
        canonical_video_str = str(canonical_video)
        if data.get("videoUrl") != canonical_video_str:
            payload["videoUrl"] = canonical_video_str
            changed = True

    canonical_thumb = data.get("thumbnailUrl") or data.get("thumbnail_url") or data.get("thumbnail_path")
    if canonical_thumb not in (None, ""):
        canonical_thumb_str = str(canonical_thumb)
        if data.get("thumbnailUrl") != canonical_thumb_str:
            payload["thumbnailUrl"] = canonical_thumb_str
            changed = True

    canonical_device = data.get("deviceId") or data.get("device_id")
    if canonical_device not in (None, ""):
        canonical_device_str = str(canonical_device)
        if data.get("deviceId") != canonical_device_str:
            payload["deviceId"] = canonical_device_str
            changed = True

    canonical_user = data.get("userId") or data.get("user_id")
    if canonical_user not in (None, ""):
        canonical_user_str = str(canonical_user)
        if data.get("userId") != canonical_user_str:
            payload["userId"] = canonical_user_str
            changed = True

    if "alerttype" in data:
        payload["alerttype"] = DELETE_FIELD
        changed = True
    if "alert_type" in data:
        payload["alert_type"] = DELETE_FIELD
        changed = True
    if "video_url" in data:
        payload["video_url"] = DELETE_FIELD
        changed = True
    if "video_path" in data:
        payload["video_path"] = DELETE_FIELD
        changed = True
    if "thumbnail_url" in data:
        payload["thumbnail_url"] = DELETE_FIELD
        changed = True
    if "thumbnail_path" in data:
        payload["thumbnail_path"] = DELETE_FIELD
        changed = True
    if "device_id" in data:
        payload["device_id"] = DELETE_FIELD
        changed = True
    if "user_id" in data:
        payload["user_id"] = DELETE_FIELD
        changed = True

    return payload, changed


def cleanup_alert_type_fields(
    db,
    *,
    apply: bool,
    limit: int = 0,
    include_legacy_root: bool = True,
) -> Dict[str, int]:
    scanned = 0
    changed = 0
    written = 0

    def _process_doc(doc) -> None:
        nonlocal scanned, changed, written
        scanned += 1
        update, is_changed = build_alert_type_update(doc.to_dict() or {})
        if not is_changed:
            return
        changed += 1
        if apply:
            doc.reference.update(update)
            written += 1

    # Canonical project path: devices/{deviceId}/alerts/{alertId}
    docs_iter = db.collection_group("alerts").stream()
    for doc in docs_iter:
        _process_doc(doc)
        if limit and scanned >= limit:
            return {"scanned": scanned, "changed": changed, "written": written}

    # Optional legacy root collection fallback: alerts/{alertId}
    if include_legacy_root:
        for doc in db.collection("alerts").stream():
            _process_doc(doc)
            if limit and scanned >= limit:
                break

    return {"scanned": scanned, "changed": changed, "written": written}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize canonical alert/media/id fields and remove duplicate legacy keys in Firestore alerts")
    parser.add_argument("--credential", required=True, help="Path to Firebase service-account JSON")
    parser.add_argument("--apply", action="store_true", help="Execute writes. Without this flag, runs in dry-run mode.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for processed docs (0 = all).")
    parser.add_argument(
        "--no-legacy-root",
        action="store_true",
        help="Skip scanning legacy root alerts collection and only process collection_group('alerts').",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    db = init_db(Path(args.credential).resolve())
    apply = bool(args.apply)

    mode = "APPLY" if apply else "DRY-RUN"
    print(f"Starting alert field cleanup in {mode} mode")

    stats = cleanup_alert_type_fields(
        db,
        apply=apply,
        limit=max(0, int(args.limit)),
        include_legacy_root=not bool(args.no_legacy_root),
    )

    print("Cleanup summary")
    print(f"- scanned: {stats['scanned']}")
    print(f"- changed: {stats['changed']}")
    print(f"- written: {stats['written']}")

    if not apply:
        print("Dry-run only. Re-run with --apply to persist changes.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

