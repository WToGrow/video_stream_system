from __future__ import annotations

from typing import List

import cv2


def can_read_camera(index: int) -> bool:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return False

    ok, frame = cap.read()
    cap.release()
    return ok and frame is not None and getattr(frame, "size", 0) > 0


def list_available_cameras(max_index_exclusive: int = 5) -> List[int]:
    available = []
    for i in range(max_index_exclusive):
        if can_read_camera(i):
            available.append(i)
    return available
