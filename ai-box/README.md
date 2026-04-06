# AI Box

Production-oriented edge AI security pipeline for NVIDIA Jetson devices.

## Features

- Auto camera discovery (RTSP, ONVIF, Zeroconf)
- Multi-camera asynchronous ingestion
- Local inference pipeline (object + pose + action)
- Event classification (`NORMAL`, `SUSPICIOUS`, `HIGH_RISK`)
- Rolling frame buffer and incident clip export
- Firebase event logging + video upload
- Realtime remote config updates from Firestore
- Prometheus metrics for observability
- Jetson-focused GPU optimization hooks (CUDA, FP16, TensorRT-ready)

## Project Layout

See the source tree in this repository:

- `core/`: inference, event logic, pipeline, frame buffer
- `cameras/`: discovery, stream readers, camera manager
- `edge/`: GPU and Jetson optimizations
- `cloud/`: Firebase client, config listener, upload queue
- `networking/`: GStreamer UDP sender/receiver wrappers
- `monitoring/`: Prometheus metrics
- `scripts/`: runtime entrypoint

## Quick Start

1. Install dependencies.
2. Update `configs/device_config.yaml` and `configs/model_config.yaml`.
3. Add Firebase service account JSON path in device config.
4. Start the runtime script.

```bash
python -m pip install -r requirements.txt
python scripts/start_ai_box.py --device-config configs/device_config.yaml --model-config configs/model_config.yaml
```

Deployment validation (no camera ingestion):

```bash
python scripts/start_ai_box.py --device-config configs/device_config.yaml --model-config configs/model_config.yaml --dry-run --dry-run-seconds 3
```

Non-strict deployment validation (warn and continue):

```bash
python scripts/start_ai_box.py --device-config configs/device_config.yaml --model-config configs/model_config.yaml --dry-run --dry-run-seconds 3 --no-strict
```

Rendered local sample video preview (for testing):

```bash
python scripts/start_ai_box.py --device-config configs/device_config.yaml --model-config configs/model_config.yaml --sample-video data/sample_videos/Video1.mp4 --display --max-frames 500
```

Save rendered annotated output to MP4:

```bash
python scripts/start_ai_box.py --device-config configs/device_config.yaml --model-config configs/model_config.yaml --sample-video data/sample_videos/Video1.mp4 --save-rendered --rendered-output data/results/rendered_preview.mp4 --max-frames 500
```

Overlay display tuning is available in `configs/device_config.yaml` under `display`:

- `box_thickness`
- `font_scale`
- `hud_mode` (`compact`, `broadcast`, `minimal`)
- `pose_confidence_threshold`
- `pose_outer_radius_px`
- `pose_inner_radius_px`
- `pose_ring_thickness_px`
- `pose_limb_thickness_px`
- `show_action_banner`
- `focus_single_person`

Display severity colors are fixed for quick operator readability:

- `NORMAL` = green
- `SUSPICIOUS` = amber
- `HIGH_RISK` = red

Pose joints are rendered as circular rings (not filled points) with white skeleton lines.

Custom object detection is controlled in `configs/model_config.yaml` under `object_detector`:

- `model_path` (use your trained weights, default `weights/best.pt`)
- `allowed_labels` (renders/detects only these custom object classes)
- `suspicious_labels` (which detected classes contribute to suspicious event logic)

For hand-in-bag use cases, default config targets `weights/best.pt` with:

- `allowed_labels: ["hand_in_bag", "object_in_bag"]`
- `suspicious_labels: ["hand_in_bag", "object_in_bag"]`

Dry-run exits with code `0` on success, `2` on validation failures in strict mode, and `1` on unexpected runtime errors.

## Multi-Model Runtime Flow

`scripts/start_ai_box.py` now runs a staged pipeline in `core/multi_model_pipeline.py`:

1. person detection
2. object detection
3. pose feature extraction
4. action classification (`asone/shopliftingmodel.h5`)
5. temporal track fusion (lightweight per-person tracking + score smoothing + label persistence)
6. fused score -> `EventDetector`

The pipeline is fully config-driven through `configs/model_config.yaml`.
Use each `enabled` flag to switch stages on/off per device tier.

## Notes for Jetson

- Install the Jetson-compatible PyTorch build from NVIDIA.
- Optionally install TensorRT export/runtime dependencies.
- Keep `use_fp16: true` in `model_config.yaml` for lower latency.

## Testing

```bash
python -m pytest tests -q
```

## Firestore Bootstrap

To create the Firestore hierarchy used by this project (`users/...`, `devices/...`, nested `alerts` and `settings`) run:

```bash
python scripts/bootstrap_firestore.py --credential secrets/your-service-account.json --user-id user001 --device-id device001 --user-name "Store Owner" --user-email "owner@example.com"
```

The runtime reads device tuning config from:

- `devices/{deviceId}/settings/{configId}.config`

Hot-applied device settings currently supported from Firestore:

- `alert_enabled`
- `active_time_start`
- `active_time_end`
- `alert_sensitivity`
- `alert_cooldown_seconds`
- `confidence_threshold`
- `detection_interval`
- `model_selection`
- display tuning keys such as `box_thickness`, `font_scale`, `hud_mode`, and pose overlay sizes

Recorded but restart-sensitive settings:

- `camera_count`
- `camera_username`
- `camera_password`

Local `configs/device_config.yaml` also supports camera credentials under `cameras`:

- `cameras.camera_username`
- `cameras.camera_password`

When set, credentials are injected into RTSP URLs that do not already contain
userinfo (`rtsp://user:pass@host/...`). Existing URL credentials are preserved.

Debounced auto-restart behavior is controlled in `configs/device_config.yaml` under `restart`:

- `auto_on_config_change` (default `true`)
- `debounce_seconds` (default `45`)

When restart-sensitive keys change, runtime status is written to:

- `devices/{deviceId}/settings_runtime/status`

The status document includes restart lifecycle fields such as:

- `restart_state` (`idle`, `pending`, `triggered`)
- `restart_pending_keys`
- `restart_scheduled_at`

The runtime writes incidents (alerts) to:

- `devices/{deviceId}/alerts/{alertId}`

Alert recipient targeting is scoped to users linked to the device. Runtime resolves linked users from:

- `devices/{deviceId}/members/{userId}`
- `users/{userId}/devices/{deviceId}`

Each alert document includes `targetUserIds` for downstream notification fan-out.

Fresh Firestore bootstrap (canonical structure):

```bash
python scripts/bootstrap_firestore.py --credential secrets/your-service-account.json --user-id yourUserId --device-id yourDeviceId
```

## Operational Guidance

- Run under a process supervisor (`systemd` or Docker restart policy).
- Mount persistent storage for incident clips.
- Scrape `/metrics` endpoint with Prometheus for health monitoring.

