from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Iterable

import cv2
import numpy as np


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def write_mp4(frames: Iterable[np.ndarray], output_path: str, fps: int, frame_size: tuple[int, int]) -> str:
    ensure_dir(os.path.dirname(output_path) or ".")
    # noinspection PyUnresolvedReferences
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open: {output_path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return output_path

