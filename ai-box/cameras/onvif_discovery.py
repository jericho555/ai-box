from __future__ import annotations

from typing import List

from cameras.discovery import CameraEndpoint


class OnvifDiscovery:
    """Minimal ONVIF discovery placeholder.

    In production, replace with WS-Discovery based probing and credential-aware profile
    negotiation to derive camera RTSP URLs.
    """

    def discover(self) -> List[CameraEndpoint]:
        return []

