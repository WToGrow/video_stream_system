from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2


class PlaybackService:
    def __init__(self) -> None:
        self.cap: Optional[cv2.VideoCapture] = None
        self.paused = False
        self._duration_seconds: float = 0.0

    def open(self, file_path: Path) -> None:
        self.release()
        self.cap = cv2.VideoCapture(str(file_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {file_path}")
        self.paused = False

        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        self._duration_seconds = float(total_frames / max(fps, 1))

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
        target_seconds = max(0.0, min(float(seconds), self._duration_seconds if self._duration_seconds > 0 else float(seconds)))
        target_frame = int(target_seconds * fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    def seek_relative_seconds(self, delta_seconds: int) -> None:
        if not self.cap:
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        current_frame = self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0
        current_seconds = current_frame / max(fps, 1)
        self.seek_seconds(int(current_seconds + delta_seconds))

    def get_current_seconds(self) -> int:
        if not self.cap:
            return 0
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        current_frame = self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0
        return int(current_frame / max(fps, 1))

    def get_duration_seconds(self) -> int:
        return int(self._duration_seconds)

    def release(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
        self._duration_seconds = 0.0
