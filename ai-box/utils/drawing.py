from __future__ import annotations

import cv2
import numpy as np


def draw_label(frame: np.ndarray, text: str, color: tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    rendered = frame.copy()
    cv2.putText(rendered, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return rendered

