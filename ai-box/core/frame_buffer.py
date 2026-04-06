from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

import numpy as np


@dataclass
class BufferedFrame:
    ts: float
    frame: np.ndarray


class FrameBuffer:
    def __init__(self, seconds: int = 10, fps: int = 20) -> None:
        self.max_frames = max(1, seconds * fps)
        self._buffers: Dict[str, Deque[BufferedFrame]] = defaultdict(lambda: deque(maxlen=self.max_frames))
        self._lock = threading.Lock()

    def push(self, camera_id: str, frame: np.ndarray, ts: float) -> None:
        with self._lock:
            self._buffers[camera_id].append(BufferedFrame(ts=ts, frame=frame.copy()))

    def get_recent(self, camera_id: str, seconds: int) -> List[np.ndarray]:
        with self._lock:
            if camera_id not in self._buffers:
                return []
            frames = list(self._buffers[camera_id])
        if not frames:
            return []
        cutoff = frames[-1].ts - float(seconds)
        return [item.frame for item in frames if item.ts >= cutoff]

    def get_window(self, camera_id: str, start_ts: float, end_ts: float) -> List[np.ndarray]:
        with self._lock:
            frames = list(self._buffers.get(camera_id, []))
        return [item.frame for item in frames if start_ts <= item.ts <= end_ts]

    def latest_size(self, camera_id: str) -> int:
        with self._lock:
            return len(self._buffers.get(camera_id, []))

