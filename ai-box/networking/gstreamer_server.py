from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GStreamerBind:
	port: int


def _parse_bind_address(bind_address: str) -> GStreamerBind:
	value = str(bind_address).strip()
	if not value:
		raise ValueError("bind_address cannot be empty")

	if value.startswith("udp://"):
		value = value[len("udp://") :]

	# Compatibility for previous tcp://*:5555 style values.
	if value.startswith("tcp://"):
		value = value[len("tcp://") :]

	if ":" in value:
		_host, raw_port = value.rsplit(":", 1)
	else:
		raw_port = value
	port = int(raw_port)
	if port <= 0:
		raise ValueError("port must be > 0")
	return GStreamerBind(port=port)


class GStreamerServer:
	"""Receives frames over GStreamer/UDP."""

	def __init__(self, bind_address: str = "tcp://*:5555") -> None:
		self.bind = _parse_bind_address(bind_address)
		self.bind_address = bind_address
		self._camera_name = f"gst:{self.bind.port}"
		pipeline = (
			f"udpsrc port={self.bind.port} caps=\"application/x-rtp, media=video, encoding-name=H264, payload=96\" ! "
			"rtph264depay ! avdec_h264 ! videoconvert ! appsink sync=false drop=true max-buffers=1"
		)
		capture_ctor = getattr(cv2, "VideoCapture")
		cap_gstreamer = int(getattr(cv2, "CAP_GSTREAMER", 0))
		self._capture = capture_ctor(pipeline, cap_gstreamer)
		if not self._capture.isOpened():
			self._capture.release()
			self._capture = None

	def recv(self) -> Optional[Tuple[str, np.ndarray]]:
		if self._capture is None:
			return None
		ok, frame = self._capture.read()
		if not ok or frame is None:
			return None
		return self._camera_name, frame

	def close(self) -> None:
		if self._capture is not None:
			self._capture.release()
			self._capture = None


__all__ = ["GStreamerBind", "GStreamerServer"]

