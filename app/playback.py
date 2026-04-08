from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2


class PlaybackService:
    def __init__(self) -> None:
        self.cap: Optional[cv2.VideoCapture] = None
        self.paused = False

    def open(self, file_path: Path) -> None:
        self.release()
        self.cap = cv2.VideoCapture(str(file_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {file_path}")
        self.paused = False

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def read_frame(self):
        if not self.cap or self.paused:
            return False, None
        return self.cap.read()

    def seek_seconds(self, seconds: int) -> None:
        if not self.cap:
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        target_frame = int(seconds * fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    def release(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
