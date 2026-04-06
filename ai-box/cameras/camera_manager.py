from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import AsyncIterator, Dict, Iterable
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np

from .discovery import CameraEndpoint, ZeroconfDiscovery
from .onvif_discovery import OnvifDiscovery
from .rtsp_stream import RTSPStream


@dataclass
class CameraFrame:
    camera_id: str
    frame: np.ndarray
    ts: float


class CameraManager:
    def __init__(
        self,
        rtsp_urls: Iterable[str],
        discovery_interval_seconds: int = 20,
        camera_username: str = "",
        camera_password: str = "",
    ) -> None:
        self.discovery_interval_seconds = discovery_interval_seconds
        self._streams: Dict[str, RTSPStream] = {}
        self._rtsp_urls = list(rtsp_urls)
        self._camera_username = str(camera_username or "").strip()
        self._camera_password = str(camera_password or "")
        self._zeroconf = ZeroconfDiscovery()
        self._onvif = OnvifDiscovery()
        self._running = False

    def set_credentials(self, camera_username: str = "", camera_password: str = "") -> None:
        self._camera_username = str(camera_username or "").strip()
        self._camera_password = str(camera_password or "")

    def start(self) -> None:
        self._running = True
        for idx, url in enumerate(self._rtsp_urls):
            auth_url = self._inject_credentials(url)
            self._start_stream(CameraEndpoint(camera_id=f"static-{idx}", rtsp_url=auth_url))

    def stop(self) -> None:
        self._running = False
        for stream in self._streams.values():
            stream.stop()

    def camera_count(self) -> int:
        return len(self._streams)

    async def discover_new_cameras(self) -> None:
        while self._running:
            # Run blocking discovery methods in a thread executor to avoid
            # blocking the event loop (each call may sleep for several seconds).
            discovered = await asyncio.to_thread(lambda: self._zeroconf.discover() + self._onvif.discover())
            for endpoint in discovered:
                self._start_stream(
                    CameraEndpoint(
                        camera_id=endpoint.camera_id,
                        rtsp_url=self._inject_credentials(endpoint.rtsp_url),
                    )
                )
            await asyncio.sleep(self.discovery_interval_seconds)

    async def frames(self) -> AsyncIterator[CameraFrame]:
        while self._running:
            emitted = False
            for camera_id, stream in list(self._streams.items()):
                frame = stream.read(timeout=0.01)
                if frame is None:
                    continue
                emitted = True
                yield CameraFrame(camera_id=camera_id, frame=frame, ts=time.time())
            if not emitted:
                await asyncio.sleep(0.01)

    def _start_stream(self, endpoint: CameraEndpoint) -> None:
        if endpoint.camera_id in self._streams:
            return
        stream = RTSPStream(camera_id=endpoint.camera_id, rtsp_url=endpoint.rtsp_url)
        stream.start()
        self._streams[endpoint.camera_id] = stream

    def _inject_credentials(self, rtsp_url: str) -> str:
        """Inject configured credentials into RTSP URL when userinfo is missing."""
        if not self._camera_username:
            return rtsp_url
        try:
            parsed = urlsplit(str(rtsp_url))
            # Preserve explicit credentials already present on the URL.
            if parsed.username:
                return rtsp_url
            host = parsed.hostname or ""
            if not host:
                return rtsp_url
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            if parsed.port is not None:
                host = f"{host}:{parsed.port}"
            username = quote(self._camera_username, safe="")
            if self._camera_password:
                password = quote(self._camera_password, safe="")
                userinfo = f"{username}:{password}@"
            else:
                userinfo = f"{username}@"
            netloc = f"{userinfo}{host}"
            return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
        except Exception:
            return rtsp_url

