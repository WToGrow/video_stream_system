from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import cv2

from .utils import build_video_filename


class TimedVideoRecorder:
    # 初始化分段录制参数与写入状态。
    def __init__(
        self,
        output_dir: Path,
        fmt: str = "mp4",
        interval_minutes: int = 1,
        prefix: str = "video",
    ) -> None:
        self.output_dir = output_dir
        self.format = fmt.lower().replace(".", "")
        self.interval_minutes = interval_minutes
        self.prefix = prefix

        self.writer: Optional[cv2.VideoWriter] = None
        self.current_path: Optional[Path] = None
        self.next_rotation_time: Optional[datetime] = None
        self.is_recording = False

    # 根据当前格式返回对应的视频编码器。
    def _fourcc(self) -> int:
        if self.format == "avi":
            return cv2.VideoWriter_fourcc(*"XVID")
        return cv2.VideoWriter_fourcc(*"mp4v")

    # 标记录制开始。
    def start(self) -> None:
        self.is_recording = True

    # 停止录制并释放写入器。
    def stop(self) -> None:
        self.is_recording = False
        self._release_writer()

    # 安全释放当前视频写入器。
    def _release_writer(self) -> None:
        if self.writer:
            self.writer.release()
            self.writer = None

    # 按当前参数创建新的分段文件写入器。
    def _open_new_writer(self, frame_size: Tuple[int, int], fps: int) -> Path:
        self._release_writer()
        self.current_path = build_video_filename(self.prefix, self.format, self.output_dir)
        self.writer = cv2.VideoWriter(
            str(self.current_path),
            self._fourcc(),
            float(max(fps, 1)),
            frame_size,
        )
        self.next_rotation_time = datetime.now() + timedelta(minutes=self.interval_minutes)
        return self.current_path

    # 写入一帧画面并在到时后自动切分新文件。
    def write(self, frame, fps: int) -> Optional[Path]:
        if not self.is_recording:
            return None

        h, w = frame.shape[:2]
        frame_size = (w, h)
        created_new_file = None

        if self.writer is None or (
            self.next_rotation_time and datetime.now() >= self.next_rotation_time
        ):
            created_new_file = self._open_new_writer(frame_size=frame_size, fps=fps)

        if self.writer:
            self.writer.write(frame)
        return created_new_file
