from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class GStreamerTarget:
	host: str
	port: int


def _parse_target(target: str) -> GStreamerTarget:
	value = str(target).strip()
	if not value:
		raise ValueError("target cannot be empty")

	if value.startswith("udp://"):
		value = value[len("udp://") :]

	if ":" not in value:
		raise ValueError("target must be in host:port format or udp://host:port")

	host, raw_port = value.rsplit(":", 1)
	host = host.strip() or "127.0.0.1"
	port = int(raw_port)
	if port <= 0:
		raise ValueError("port must be > 0")
	return GStreamerTarget(host=host, port=port)


class GStreamerClient:
	"""Streams frames over GStreamer/UDP."""

	def __init__(self, target: str, sender_name: str) -> None:
		self.target = _parse_target(target)
		self.sender_name = sender_name
		self._writer = None
		self._writer_shape: tuple[int, int] | None = None

	def _build_pipeline(self, width: int, height: int) -> str:
		return (
			"appsrc is-live=true block=false format=time "
			f"caps=video/x-raw,format=BGR,width={width},height={height},framerate=30/1 ! "
			"videoconvert ! x264enc tune=zerolatency speed-preset=ultrafast bitrate=2000 key-int-max=30 ! "
			"rtph264pay config-interval=1 pt=96 ! "
			f"udpsink host={self.target.host} port={self.target.port} sync=false async=false"
		)

	def _ensure_writer(self, frame: np.ndarray) -> None:
		height, width = frame.shape[:2]
		shape = (width, height)
		if self._writer is not None and self._writer_shape == shape:
			return

		self.close()
		fourcc = getattr(cv2, "VideoWriter_fourcc")
		writer_ctor = getattr(cv2, "VideoWriter")
		cap_gstreamer = int(getattr(cv2, "CAP_GSTREAMER", 0))
		self._writer = writer_ctor(
			self._build_pipeline(width=width, height=height),
			cap_gstreamer,
			fourcc(*"H264"),
			30.0,
			(width, height),
			True,
		)
		self._writer_shape = shape
		if not self._writer.isOpened():
			self.close()
			raise RuntimeError(
				f"Unable to open GStreamer sender to udp://{self.target.host}:{self.target.port}"
			)

	def send(self, frame: np.ndarray) -> Optional[bytes]:
		self._ensure_writer(frame)
		if self._writer is None:
			return None

		self._writer.write(frame)
		return b"OK"

	def close(self) -> None:
		if self._writer is not None:
			self._writer.release()
			self._writer = None
			self._writer_shape = None


__all__ = ["GStreamerClient", "GStreamerTarget"]

