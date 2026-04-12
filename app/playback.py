from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2


class PlaybackService:
    # 初始化回放服务状态并准备视频句柄。
    # 执行对应功能逻辑。
    def __init__(self) -> None:
        self.cap: Optional[cv2.VideoCapture] = None
        self.paused = False
        self._duration_seconds: float = 0.0
        self.current_file_path: Optional[Path] = None

    # 打开本地视频并计算总时长。
    def open(self, file_path: Path) -> None:
        self.release()
        try:
            self.cap = cv2.VideoCapture(str(file_path))
            if not self.cap.isOpened():
                raise RuntimeError(f"无法打开视频文件: {file_path}")

            self.paused = False
            self.current_file_path = file_path

            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
            total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            self._duration_seconds = float(total_frames / max(fps, 1))
        except Exception:
            self.release()
            raise

    # 切换回放暂停状态并返回当前状态。
    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    # 读取下一帧回放画面。
    def read_frame(self):
        if not self.cap or self.paused:
            return False, None
        try:
            return self.cap.read()
        except Exception:
            self.release()
            return False, None

    # 跳转到指定秒数位置。
    def seek_seconds(self, seconds: int) -> None:
        if not self.cap:
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        target_seconds = max(0.0, min(float(seconds), self._duration_seconds if self._duration_seconds > 0 else float(seconds)))
        target_frame = int(target_seconds * fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    # 按相对秒数进行快进或快退。
    def seek_relative_seconds(self, delta_seconds: int) -> None:
        if not self.cap:
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        current_frame = self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0
        current_seconds = current_frame / max(fps, 1)
        self.seek_seconds(int(current_seconds + delta_seconds))

    # 获取当前播放位置（秒）。
    def get_current_seconds(self) -> int:
        if not self.cap:
            return 0
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        current_frame = self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0
        return int(current_frame / max(fps, 1))

    # 获取视频总时长（秒）。
    def get_duration_seconds(self) -> int:
        return int(self._duration_seconds)

    # 释放回放资源并重置状态。
    def release(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
        self._duration_seconds = 0.0
        self.current_file_path = None
