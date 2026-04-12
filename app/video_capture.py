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
    # 初始化摄像头索引与采集参数。
    def __init__(self, camera_index: int, settings: CaptureSettings) -> None:
        self.camera_index = camera_index
        self.settings = settings
        self.cap: Optional[cv2.VideoCapture] = None

    # 打开摄像头：优先 CAP_DSHOW，失败时自动回退到默认后端。
    def open(self) -> None:
        self.release()
        try:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                raise RuntimeError("无法打开摄像头，请检查设备或权限。")
            self._apply_settings()
        except Exception:
            self.release()
            raise

    # 将采集参数写入到当前摄像头句柄。
    def _apply_settings(self) -> None:
        if not self.cap:
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.settings.fps)

    # 读取一帧摄像头画面。
    def read(self):
        if not self.cap:
            raise RuntimeError("摄像头未打开。")
        try:
            return self.cap.read()
        except Exception as e:
            self.release()
            raise RuntimeError(f"读取摄像头画面异常: {e}") from e

    # 获取摄像头当前生效的分辨率与帧率。
    def get_actual_settings(self) -> Tuple[int, int, int]:
        if not self.cap:
            return self.settings.width, self.settings.height, self.settings.fps
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        return width, height, fps

    # 释放摄像头资源。
    def release(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
