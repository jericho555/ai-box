from __future__ import annotations

import socket
import time
from dataclasses import dataclass
from typing import List

try:
    from zeroconf import ServiceBrowser, ServiceStateChange, Zeroconf
except Exception:  # pragma: no cover
    ServiceBrowser = ServiceStateChange = Zeroconf = None


@dataclass
class CameraEndpoint:
    camera_id: str
    rtsp_url: str


class ZeroconfDiscovery:
    def __init__(self, timeout_seconds: float = 2.0) -> None:
        self.timeout_seconds = timeout_seconds

    def discover(self) -> List[CameraEndpoint]:
        if Zeroconf is None:
            return []

        endpoints: list[CameraEndpoint] = []
        zeroconf = Zeroconf()

        def on_service_state_change(zeroconf_obj, service_type, name, state_change):
            if state_change != ServiceStateChange.Added:
                return
            info = zeroconf_obj.get_service_info(service_type, name)
            if not info or not info.addresses:
                return
            address = socket.inet_ntoa(info.addresses[0])
            rtsp = f"rtsp://{address}:554/stream"
            endpoints.append(CameraEndpoint(camera_id=name, rtsp_url=rtsp))

        ServiceBrowser(zeroconf, "_rtsp._tcp.local.", handlers=[on_service_state_change])

        time.sleep(self.timeout_seconds)
        zeroconf.close()
        return endpoints

