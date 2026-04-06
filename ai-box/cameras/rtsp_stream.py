from __future__ import annotations

import threading
import time
from queue import Empty, Full, Queue
from typing import Optional

import cv2
import numpy as np


class RTSPStream:
    def __init__(self, camera_id: str, rtsp_url: str, queue_size: int = 8) -> None:
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self._frames: Queue[np.ndarray] = Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def read(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        try:
            return self._frames.get(timeout=timeout)
        except Empty:
            return None

    def _reader_loop(self) -> None:
        consecutive_failures = 0
        video_capture = getattr(cv2, "VideoCapture")
        cap = video_capture(self.rtsp_url)
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    consecutive_failures += 1
                    time.sleep(0.05)
                    # Reconnect after 20 consecutive read failures (~1 s of retrying)
                    if consecutive_failures >= 20:
                        cap.release()
                        cap = video_capture(self.rtsp_url)
                        consecutive_failures = 0
                    continue
                consecutive_failures = 0
                try:
                    self._frames.put_nowait(frame)
                except Full:
                    try:
                        self._frames.get_nowait()
                    except Empty:
                        pass
                    self._frames.put_nowait(frame)
        finally:
            cap.release()

