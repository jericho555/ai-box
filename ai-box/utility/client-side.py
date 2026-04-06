#!/usr/bin/env python3.10
"""
Dynamic RTSP and ONVIF discovery with GStreamer forwarding
Hotplug, Prometheus metrics, and load-aware distribution
for Jetson Orins (AI-optimized)
"""
from __future__ import annotations

import asyncio
import importlib
import cv2
import logging
import os
import signal
import socket
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Set, Optional

from zeroconf import ServiceBrowser, ServiceListener, Zeroconf
from onvif import ONVIFCamera
import prometheus_client as prom

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _import_symbol(module_name: str, symbol_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


GStreamerClient = _import_symbol("networking.gstreamer_client", "GStreamerClient")

# ---------- logging ---------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("camera_agent")


# ---------- config -----------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Config:
    gst_targets: list[str] = field(default_factory=lambda:
    [
        t
        for t in (os.getenv("GST_TARGETS") or os.getenv("ZMQ_TARGETS", "udp://127.0.0.1:5555")).split(",")
        if t
    ]
                                   )
    discover_timeout: int = field(default_factory=lambda: int(os.getenv("DISCOVER_TIMEOUT", "5")))
    hotplug_interval: int = field(default_factory=lambda: int(os.getenv("HOTPLUG_INTERVAL", "15")))
    onvif_user: str = field(default_factory=lambda: os.getenv("ONVIF_USER", "admin"))
    onvif_pass: str = field(default_factory=lambda: os.getenv("ONVIF_PASS", "admin"))
    onvif_port: int = field(default_factory=lambda: int(os.getenv("ONVIF_PORT", "80")))
    max_cameras: int | None = field(default_factory=lambda:
    int(v) if (v := os.getenv("MAX_CAMERAS")) else None
                                    )
    reconnect_interval: float = field(default_factory=lambda: float(os.getenv("RECONNECT_INTERVAL", "5")))
    prom_port: int = field(default_factory=lambda: int(os.getenv("PROM_PORT", "8000")))
    log_frame_every: int = field(default_factory=lambda: int(os.getenv("LOG_FRAME_EVERY", "30")))
    max_probe_concurrency: int = field(default_factory=lambda: int(os.getenv("MAX_PROBE_CONCURRENCY", "8")))


CFG = Config()

if not CFG.gst_targets:
    raise SystemExit("GST_TARGETS is empty, set environment variable GST_TARGETS")

# ---------- Prometheus metrics ---------------------------------------------
prom.start_http_server(CFG.prom_port)

FRAMES_SENT = prom.Counter("frames_sent_total", "Total frames sent", ["camera_id"])
RECONNECTS = prom.Counter("camera_reconnects_total", "Total reconnect attempts", ["camera_id"])
ACTIVE_CAMERAS = prom.Gauge("active_cameras", "Active camera count")
LOAD_DIST = prom.Counter("load_balance_target_frames_total", "Frames sent to each GST target", ["target"])
TARGET_FAILOVER = prom.Counter("load_balance_failover_total", "Failover count per target", ["from_target", "to_target"])
TARGET_LOAD = prom.Gauge("target_active_cameras", "Number of cameras currently assigned per target", ["target"])


# ---------- zeroconf listener -----------------------------------------------
class RTSPListener(ServiceListener):
    def __init__(self) -> None:
        self.rtsp_urls: Set[str] = set()
        self.onvif_hosts: Set[str] = set()

    def add_service(self, zc: Zeroconf, type_, name) -> None:
        try:
            info = zc.get_service_info(type_, name)
            if not info:
                return
            host = socket.inet_ntoa(info.addresses[0])
            if info.port == 554:
                self.rtsp_urls.add(f"rtsp://{host}:554/live")
            self.onvif_hosts.add(host)
        except Exception as exc:
            logger.debug("Zeroconf add_service error: %s", exc)


# ---------- discovery functions ---------------------------------------------
async def discover_zeroconf() -> tuple[Set[str], Set[str]]:
    listener = RTSPListener()
    zc = Zeroconf()
    browser = ServiceBrowser(zc, "_rtsp._tcp.local.", listener)
    await asyncio.sleep(CFG.discover_timeout)
    browser.cancel()
    zc.close()
    return listener.rtsp_urls, listener.onvif_hosts


async def probe_onvif(host: str) -> Optional[str]:
    def _probe():
        try:
            cam = ONVIFCamera(host, CFG.onvif_port, CFG.onvif_user, CFG.onvif_pass)
            media = cam.create_media_service()
            profiles = media.GetProfiles()
            if not profiles:
                return None
            return media.GetStreamUri({
                "StreamSetup": {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}},
                "ProfileToken": profiles[0].token,
            }).Uri
        except Exception as exc:
            logger.debug("ONVIF probe failed for %s: %s", host, exc)
            return None

    return await asyncio.to_thread(_probe)


async def discover_all() -> list[str]:
    rtsp_urls, hosts = await discover_zeroconf()
    sem = asyncio.Semaphore(CFG.max_probe_concurrency)

    async def sem_probe(h):
        async with sem:
            return await probe_onvif(h)

    results = await asyncio.gather(*(sem_probe(h) for h in hosts))
    all_urls = list(rtsp_urls | {u for u in results if u})
    if CFG.max_cameras:
        all_urls = all_urls[:CFG.max_cameras]
    return all_urls


# ---------- sender pool ------------------------------------------------------
class SenderPool:
    def __init__(self, targets: list[str]):
        self.targets = targets
        self.senders: Dict[str, GStreamerClient] = {}
        for t in targets:
            try:
                self.senders[t] = GStreamerClient(target=t, sender_name="camera_agent")
            except Exception as exc:
                logger.warning("Failed to create GStreamer sender for %s: %s", t, exc)

    def get_sender(self, target: str) -> GStreamerClient:
        if target not in self.senders:
            self.senders[target] = GStreamerClient(target=target, sender_name="camera_agent")
        return self.senders[target]


# ---------- load-aware assignment -------------------------------------------
def pick_least_loaded_target() -> str:
    loads = {t: TARGET_LOAD.labels(t)._value.get() for t in CFG.gst_targets}
    target = min(loads, key=loads.get)
    return target


# ---------- camera worker ----------------------------------------------------
async def camera_worker(url: str, cam_id: str, target: str, pool: SenderPool, stop_event: asyncio.Event) -> None:
    sender = pool.get_sender(target)
    cap: Optional[Any] = None
    reconnect_after = 0.0
    frame_count = 0
    video_capture = getattr(cv2, "VideoCapture")
    cap_gstreamer = int(getattr(cv2, "CAP_GSTREAMER", 0))
    cap_prop_buffersize = int(getattr(cv2, "CAP_PROP_BUFFERSIZE", 38))

    logger.info("Worker %s -> %s starting", cam_id, target)
    try:
        while not stop_event.is_set():
            now = time.time()

            if cap is None and now >= reconnect_after:
                gst_pipeline = (
                    f"rtspsrc location={url} latency=100 ! "
                    "rtph264depay ! h264parse ! nvv4l2decoder ! "
                    "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! appsink"
                )
                cap = await asyncio.to_thread(video_capture, gst_pipeline, cap_gstreamer)
                await asyncio.sleep(0)
                if cap is None:
                    reconnect_after = now + CFG.reconnect_interval
                    await asyncio.sleep(CFG.reconnect_interval)
                    continue

                with suppress(Exception):
                    cap.set(cap_prop_buffersize, 1)
                opened = await asyncio.to_thread(cap.isOpened)
                if not opened:
                    logger.warning("Cannot open %s – retry in %ss", url, CFG.reconnect_interval)
                    RECONNECTS.labels(cam_id).inc()
                    await asyncio.to_thread(cap.release)
                    cap = None
                    reconnect_after = now + CFG.reconnect_interval
                    await asyncio.sleep(CFG.reconnect_interval)
                    continue

            if cap:
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok or frame is None:
                    logger.warning("Lost stream %s – reconnecting", url)
                    RECONNECTS.labels(cam_id).inc()
                    await asyncio.to_thread(cap.release)
                    cap = None
                    reconnect_after = now + CFG.reconnect_interval
                    await asyncio.sleep(CFG.reconnect_interval)
                    continue

                try:
                    sender.sender_name = cam_id
                    await asyncio.to_thread(sender.send, frame)
                except Exception as exc:
                    logger.warning("Send failed from %s to %s: %s, failing over", cam_id, target, exc)
                    new_target = pick_least_loaded_target()
                    TARGET_FAILOVER.labels(from_target=target, to_target=new_target).inc()
                    target = new_target
                    sender = pool.get_sender(target)
                    continue

                frame_count += 1
                LOAD_DIST.labels(target).inc()
                FRAMES_SENT.labels(cam_id).inc()

                if frame_count % CFG.log_frame_every == 0:
                    logger.debug("Sent %d frames from %s -> %s", frame_count, cam_id, target)

            await asyncio.sleep(0)

    except asyncio.CancelledError:
        logger.info("Worker %s cancelled", cam_id)
        raise
    except Exception as exc:
        logger.exception("Worker %s crashed: %s", cam_id, exc)
    finally:
        if cap:
            try:
                await asyncio.to_thread(cap.release)
            except Exception:
                pass
        TARGET_LOAD.labels(target).dec()
        logger.info("Worker %s stopped", cam_id)


# ---------- hotplug manager --------------------------------------------------
async def hotplug_manager(pool: SenderPool, stop_event: asyncio.Event) -> None:
    tasks: Dict[str, asyncio.Task] = {}

    while not stop_event.is_set():
        try:
            urls = await discover_all()
            found = set(urls)

            add = found - set(tasks.keys())
            remove = set(tasks.keys()) - found

            for url in add:
                cam_id = f"camera_{len(tasks)}"
                target = pick_least_loaded_target()
                TARGET_LOAD.labels(target).inc()
                task = asyncio.create_task(camera_worker(url, cam_id, target, pool, stop_event))
                tasks[url] = task
                ACTIVE_CAMERAS.inc()
                logger.info("Added camera %s -> %s", cam_id, target)

            for url in remove:
                t = tasks.pop(url)
                t.cancel()
                with suppress(Exception):
                    await t
                ACTIVE_CAMERAS.dec()
                logger.info("Removed camera for url %s", url)

        except Exception as exc:
            logger.exception("Hotplug discovery loop error: %s", exc)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=CFG.hotplug_interval)
        except asyncio.TimeoutError:
            pass

    for url, t in list(tasks.items()):
        t.cancel()
    await asyncio.gather(*tasks.values(), return_exceptions=True)
    logger.info("Hotplug manager stopped")


# ---------- graceful shutdown ------------------------------------------------
def setup_signal_handlers(stop_event: asyncio.Event):
    def _on_signal(signum, _):
        logger.info("Signal %d received, stopping", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)


# ---------- main -------------------------------------------------------------
async def main():
    stop_event = asyncio.Event()
    setup_signal_handlers(stop_event)
    pool = SenderPool(CFG.gst_targets)
    logger.info("Load-aware agent initialized with targets %s", CFG.gst_targets)
    await hotplug_manager(pool, stop_event)
    for sender in pool.senders.values():
        with suppress(Exception):
            sender.close()
    logger.info("Agent exiting")


# ---------- entrypoint -------------------------------------------------------
if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        asyncio.run(main())
