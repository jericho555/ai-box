#!/usr/bin/env python3.10
"""
GStreamer Aggregation Server with Multi-Target Load Tracking and Async AI Inference
Receives frames from multiple clients and performs AI inference per camera.
Designed for Jetson Orins.
"""
from __future__ import annotations

import asyncio
import importlib
import logging
import os
import signal
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import prometheus_client as prom
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _import_symbol(module_name: str, symbol_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


GStreamerServer = _import_symbol("networking.gstreamer_server", "GStreamerServer")

# ---------- logging ---------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("gst_server")

# ---------- config ----------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Config:
    gst_bind_addrs: List[str] = field(default_factory=lambda:
        [t for t in (os.getenv("GST_BIND") or os.getenv("ZMQ_BIND", "udp://0.0.0.0:5555")).split(",") if t]
    )
    prom_port: int = int(os.getenv("PROM_PORT", "9000"))
    log_every: int = int(os.getenv("LOG_EVERY", "50"))
    reconnect_wait: float = float(os.getenv("RECONNECT_WAIT", "5.0"))
    cleanup_interval: float = float(os.getenv("CLEANUP_INTERVAL", "10.0"))
    gpu_fraction_per_camera: float = float(os.getenv("GPU_FRACTION", "0.3"))  # Fraction of GPU per camera

CFG = Config()

if not CFG.gst_bind_addrs:
    raise SystemExit("GST_BIND is empty, set environment variable GST_BIND")

# ---------- metrics ---------------------------------------------------------
prom.start_http_server(CFG.prom_port)

FRAMES_RECEIVED = prom.Counter("frames_received_total", "Frames received", ["camera_id"])
ACTIVE_SENDERS = prom.Gauge("active_senders", "Number of active sending clients")
SENDER_LATENCY = prom.Gauge("sender_latency_ms", "Latency reported by the camera", ["camera_id"])
TARGET_LOAD = prom.Gauge("target_active_cameras", "Number of active cameras per target", ["target"])

# Track cameras per target
connected_cameras: Dict[str, Dict[str, float]] = {}  # target -> {camera_id: last_seen_ts}

# Per-camera AI queues
camera_queues: Dict[str, asyncio.Queue] = {}

# ---------- AI worker per camera ------------------------------------------
async def ai_worker(cam_id: str, frame_queue: asyncio.Queue):
    torch.cuda.set_per_process_memory_fraction(CFG.gpu_fraction_per_camera, device=0)
    log.info("Loading AI model for camera %s", cam_id)
    model = torch.jit.load("model.pt").cuda().eval()

    while True:
        frame = await frame_queue.get()
        if frame is None:
            break
        try:
            img_tensor = torch.from_numpy(frame).cuda().float() / 255.0
            img_tensor = img_tensor.permute(2,0,1).unsqueeze(0)
            with torch.no_grad():
                preds = model(img_tensor)
            # TODO: Process predictions (log, save, or store)
        except Exception as e:
            log.error("AI inference failed for %s: %s", cam_id, e)
        finally:
            frame_queue.task_done()
        await asyncio.sleep(0)  # Yield control

# ---------- receiver worker -------------------------------------------------
async def receiver_worker(receiver: GStreamerServer, target_name: str) -> None:
    count = 0
    connected_cameras.setdefault(target_name, {})

    async def cleanup_disconnected():
        while True:
            now = time.time()
            stale = [cam for cam, ts in connected_cameras[target_name].items()
                     if now - ts > 2 * CFG.reconnect_wait]
            for cam in stale:
                log.info("Removing stale camera %s from target %s", cam, target_name)
                del connected_cameras[target_name][cam]
                if cam in camera_queues:
                    await camera_queues[cam].put(None)
                    del camera_queues[cam]
            TARGET_LOAD.labels(target=target_name).set(len(connected_cameras[target_name]))
            ACTIVE_SENDERS.set(sum(len(s) for s in connected_cameras.values()))
            await asyncio.sleep(CFG.cleanup_interval)

    asyncio.create_task(cleanup_disconnected())

    try:
        while True:
            try:
                packet = await asyncio.to_thread(receiver.recv)
                if packet is None:
                    await asyncio.sleep(0.02)
                    continue
                sender_id, frame = packet
            except Exception as exc:
                log.error("Image receive failed on %s: %s", target_name, exc)
                await asyncio.sleep(CFG.reconnect_wait)
                continue

            connected_cameras[target_name][sender_id] = time.time()
            TARGET_LOAD.labels(target=target_name).set(len(connected_cameras[target_name]))
            ACTIVE_SENDERS.set(sum(len(s) for s in connected_cameras.values()))

            if "|" in sender_id:
                cam, ts = sender_id.split("|")
                try:
                    latency = (time.time() - float(ts)) * 1000.0
                    SENDER_LATENCY.labels(cam).set(latency)
                    sender_id = cam
                except Exception:
                    pass

            # Create AI queue if it does not exist
            if sender_id not in camera_queues:
                camera_queues[sender_id] = asyncio.Queue(maxsize=2)
                asyncio.create_task(ai_worker(sender_id, camera_queues[sender_id]))

            # Put frame into AI queue
            try:
                await camera_queues[sender_id].put(frame)
            except asyncio.QueueFull:
                log.warning("Frame dropped for %s (queue full)", sender_id)

            count += 1
            FRAMES_RECEIVED.labels(sender_id).inc()
            if count % CFG.log_every == 0:
                log.info("Received %d frames from %s on target %s", count, sender_id, target_name)
    finally:
        receiver.close()



# ---------- main ------------------------------------------------------------
async def main() -> None:
    log.info("Starting GStreamer server on targets: %s", CFG.gst_bind_addrs)
    receivers = []
    for bind_addr in CFG.gst_bind_addrs:
        receiver = GStreamerServer(bind_address=bind_addr)
        receivers.append(asyncio.create_task(receiver_worker(receiver, target_name=bind_addr)))

    ACTIVE_SENDERS.set(0)
    log.info("Waiting for incoming images on all targets")
    await asyncio.gather(*receivers)

# ---------- graceful shutdown ------------------------------------------------
def shutdown_handler(signum: int, _: object) -> None:
    log.info("Shutdown signal received: %d", signum)
    for task in asyncio.all_tasks():
        task.cancel()

# ---------- entrypoint -------------------------------------------------------
if __name__ == "__main__":
    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    with suppress(asyncio.CancelledError):
        asyncio.run(main())
