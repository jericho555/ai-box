# The aiBox Security Project Layout

The `ai-box/` directory is the self-contained edge AI security project. All runtime code, models, vendor libraries, secrets, and applications live inside it.

## ai-box structure

```
ai-box/
├── apps/                   # Detection application entrypoints
│   ├── realtime_detector.py        # Production realtime detector (GStreamer UDP)
│   ├── realtime_detector_alt.py    # Alternate realtime pipeline
│   └── offline_video_detector.py   # Offline video test pipeline
├── asone/                  # Vendored pose/detection library
├── cameras/                # Camera discovery and RTSP stream readers
├── cloud/                  # Firebase client, config listener, upload manager
├── configs/                # YAML configuration files
│   ├── device_config.yaml
│   └── model_config.yaml
├── core/                   # Event detector, frame buffer
├── data/
│   ├── results/            # Incident clip output
│   └── sample_videos/      # Test videos for offline detection
├── edge/                   # GPU manager, Jetson optimizations
├── fonts/                  # Roboto fonts used by asone draw utilities
├── models/                 # Placeholder for converted/exported models
├── monitoring/             # Prometheus metrics
├── networking/             # GStreamer UDP sender/receiver wrappers
├── scripts/                # Runtime entrypoints
│   └── start_ai_box.py     # Main ai-box startup script
├── secrets/                # Firebase credentials (not committed to VCS)
├── tests/                  # Unit tests
├── utils/                  # Internal logging and helper utilities
├── utility/                # Media worker and device settings helpers
├── weights/                # All model weight files
│   ├── best.pt             # Custom trained detection model
│   ├── last.pt             # Last training checkpoint
│   ├── yolov7-w6-pose.pt   # Pose estimation weights
│   ├── yolov7_custom.pt    # Custom YOLOv7 weights
│   └── yolov8n.pt          # YOLOv8 nano base model
├── requirements.txt
└── README.md
```

## Launch commands

Run all commands from `ai-box/`:

```powershell
Set-Location "C:\Users\Surface\PycharmProjects\aiShop\ai-box"

# Start the production ai-box runtime
python scripts\start_ai_box.py --device-config configs\device_config.yaml --model-config configs\model_config.yaml

# Run deployment validation (no cameras needed)
python scripts\start_ai_box.py --device-config configs\device_config.yaml --model-config configs\model_config.yaml --dry-run --dry-run-seconds 3

# Run offline video detection test
python -m apps.offline_video_detector path\to\video.mp4

# Run realtime detector
python -m apps.realtime_detector

# Run alternate realtime pipeline
python -m apps.realtime_detector_alt
```

## Naming convention

- `apps/` uses role-based snake_case names.
- `utils/` = internal ai-box utilities.
- `utility/` = shared media worker and device settings helpers.

## Quick checks

```powershell
Set-Location "C:\Users\Surface\PycharmProjects\aiShop"
python -m py_compile ai-box\apps\realtime_detector.py ai-box\apps\realtime_detector_alt.py ai-box\apps\offline_video_detector.py ai-box\scripts\start_ai_box.py
python -m unittest discover -s tests -p "test_entrypoints.py" -v
python -m unittest discover -s ai-box\tests -p "test_event_detector.py" -v
```
