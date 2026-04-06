from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import firebase_admin
import yaml
from firebase_admin import credentials, firestore


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def init_db(credential_path: Path):
    if not credential_path.exists():
        raise FileNotFoundError(f"Firebase credential file not found: {credential_path}")
    if not firebase_admin._apps:
        cred = credentials.Certificate(str(credential_path))
        firebase_admin.initialize_app(cred)
    return firestore.client()


def ensure_user_device_tree(
    db,
    user_id: str,
    device_id: str,
    user_name: str,
    user_email: str,
    photo_url: str,
) -> None:
    now = utc_now()

    user_ref = db.collection("users").document(user_id)
    user_ref.set(
        {
            "name": user_name,
            "email": user_email,
            "photoUrl": photo_url,
            "lastLogin": now,
        },
        merge=True,
    )

    # users/{userId}/devices/{deviceId}
    user_device_ref = user_ref.collection("devices").document(device_id)
    user_device_ref.set(
        {
            "linkedAt": now,
            "status": "active",
        },
        merge=True,
    )

    # create sample docs for nested collections (merge-safe)
    user_device_ref.collection("subscriptions").document("default").set(
        {
            "status": "inactive",
            "startDate": now,
            "endDate": now,
        },
        merge=True,
    )
    user_device_ref.collection("payments").document("initial").set(
        {
            "amount": 0,
            "method": "",
            "months": 0,
            "phone": "",
            "status": "pending",
            "timestamp": now,
            "txRef": "",
        },
        merge=True,
    )
    user_device_ref.collection("tokens").document("default").set(
        {
            "token": "",
            "createdAt": now,
            "platform": "unknown",
        },
        merge=True,
    )

    # devices/{deviceId}
    device_ref = db.collection("devices").document(device_id)
    device_ref.set(
        {
            "ownerId": user_id,
        },
        merge=True,
    )
    device_ref.collection("members").document(user_id).set(
        {
            "linkedAt": now,
            "status": "active",
            "role": "owner",
        },
        merge=True,
    )

    # Create placeholder alert doc schema under devices/{deviceId}/alerts
    device_ref.collection("alerts").document("_schema_example").set(
        {
            "alertType": "shoplifting",
            "category": "shoplifting",
            "confidence": 0.0,
            "isViewed": False,
            "label": "NORMAL",
            "location": "",
            "severity": "NORMAL",
            "standing": "",
            "status": "open",
            "thumbnailUrl": "",
            "timestamp": now,
            "videoUrl": "",
            "deviceId": device_id,
        },
        merge=True,
    )


def ensure_device_settings(
    db,
    device_id: str,
    config_map: Dict[str, Any],
    config_id: str = "config",
    owner_id: str = "",
) -> None:
    """Write the initial settings document under devices/{deviceId}/settings/{config_id}.

    ``owner_id`` should be the UID of the device owner (i.e. the user passed to
    :func:`ensure_user_device_tree`).  When supplied it is stored as
    ``updatedBy`` so that the edge-device ownership guard accepts the document
    without additional validation.
    """
    now = utc_now()
    device_ref = db.collection("devices").document(device_id)
    doc_data: Dict[str, Any] = {
        "linkedAt": now,
        "config": config_map,
    }
    if owner_id:
        doc_data["updatedBy"] = owner_id
    device_ref.collection("settings").document(config_id).set(doc_data, merge=True)


def build_default_config(device_cfg: Dict[str, Any], model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cameras_cfg = dict(device_cfg.get("cameras", {}))
    behavior_params = dict(model_cfg.get("behavior", {}).get("params", {}))
    alert_enabled = True
    sensitivity = float(model_cfg.get("action_classifier", {}).get("suspicious_threshold", 0.55))

    return {
        "active_time_start": "00:00",
        "active_time_end": "23:59",
        "alert_enabled": alert_enabled,
        "alert_sensitivity": sensitivity,
        "alert_cooldown_seconds": int(device_cfg.get("alert_cooldown_seconds", 10)),
        "camera_count": int(len(cameras_cfg.get("rtsp_urls", []))),
        "camera_username": "",
        "camera_password": "",
        "confidence_threshold": float(model_cfg.get("person_detector", {}).get("confidence_threshold", 0.35)),
        "consecutive_frames_threshold": 3,
        "detection_interval": int(model_cfg.get("person_detector", {}).get("inference_interval", 1)),
        "model_selection": str(model_cfg.get("object_detector", {}).get("model_path", "weights/best.pt")),
        "allow_action_only_escalation": bool(behavior_params.get("allow_action_only_escalation", False)),
        "action_only_threshold": float(behavior_params.get("action_only_threshold", 0.9)),
        "action_only_min_hits": int(behavior_params.get("action_only_min_hits", 3)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap Firestore structure for ai-box.")
    parser.add_argument("--credential", required=True, help="Path to Firebase service-account JSON")
    parser.add_argument("--user-id", required=True, help="Firestore user document id")
    parser.add_argument("--user-name", default="AI Box User", help="User display name")
    parser.add_argument("--user-email", default="", help="User email")
    parser.add_argument("--photo-url", default="", help="User profile photo URL")
    parser.add_argument("--device-id", required=True, help="Device id for ai-box")
    parser.add_argument("--config-id", default="config", help="Settings doc id under devices/{deviceId}/settings")
    parser.add_argument("--device-config", default="configs/device_config.yaml", help="Device config YAML")
    parser.add_argument("--model-config", default="configs/model_config.yaml", help="Model config YAML")
    parser.add_argument(
        "--skip-schema-example",
        action="store_true",
        help="Do not create the example alert document (_schema_example)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    credential_path = Path(args.credential).resolve()

    device_cfg = load_yaml((project_root / args.device_config).resolve())
    model_cfg = load_yaml((project_root / args.model_config).resolve())
    config_map = build_default_config(device_cfg=device_cfg, model_cfg=model_cfg)

    db = init_db(credential_path)

    ensure_user_device_tree(
        db=db,
        user_id=args.user_id,
        device_id=args.device_id,
        user_name=args.user_name,
        user_email=args.user_email,
        photo_url=args.photo_url,
    )

    if args.skip_schema_example:
        db.collection("devices").document(args.device_id).collection("alerts").document("_schema_example").delete()

    ensure_device_settings(
        db=db,
        device_id=args.device_id,
        config_map=config_map,
        config_id=args.config_id,
        owner_id=args.user_id,
    )

    print("Firestore bootstrap completed successfully")
    print(f"users/{args.user_id}")
    print(f"users/{args.user_id}/devices/{args.device_id}")
    print(f"devices/{args.device_id}")
    print(f"devices/{args.device_id}/settings/{args.config_id}")
    print(f"devices/{args.device_id}/alerts/{{alertId}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

