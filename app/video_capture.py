from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2


@dataclass
class CaptureSettings:
    width: int
    height: int
    fps: int


class VideoCaptureService:
    def __init__(self, camera_index: int, settings: CaptureSettings) -> None:
        self.camera_index = camera_index
        self.settings = settings
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头，请检查设备或权限。")
        self._apply_settings()

    def _apply_settings(self) -> None:
        if not self.cap:
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.settings.fps)

    def read(self):
        if not self.cap:
            raise RuntimeError("摄像头未打开。")
        return self.cap.read()

    def get_actual_settings(self) -> Tuple[int, int, int]:
        if not self.cap:
            return self.settings.width, self.settings.height, self.settings.fps
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        return width, height, fps

    def release(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
