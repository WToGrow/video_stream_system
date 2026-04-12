from __future__ import annotations

import os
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
        self._pending_status_message: Optional[str] = None
        self._writer_size: Optional[Tuple[int, int]] = None
        self._writer_fps: Optional[int] = None
        self.segment_index = 0
        self._active_tmp_path: Optional[Path] = None

    # 根据当前格式返回对应的视频编码器。
    def _fourcc(self) -> int:
        if self.format == "avi":
            return cv2.VideoWriter_fourcc(*"XVID")
        return cv2.VideoWriter_fourcc(*"mp4v")

    def _segment_duration_seconds(self) -> int:
        return max(1, int(self.interval_minutes) * 60)

    def _rotation_trigger_time(self, start_time: datetime) -> datetime:
        # 在 90% 时触发切段，预留 10% 作为旧文件收尾与新文件初始化的安全余量。
        duration_seconds = self._segment_duration_seconds()
        trigger_seconds = max(1.0, duration_seconds * 0.9)
        return start_time + timedelta(seconds=trigger_seconds)

    # 标记录制开始。
    def start(self) -> None:
        self.is_recording = True
        self.segment_index = 0

    # 停止录制并释放写入器。
    def stop(self) -> None:
        self.is_recording = False
        self._release_writer()

    # 读取并清空最近一次录制状态提示。
    def pop_status_message(self) -> Optional[str]:
        msg = self._pending_status_message
        self._pending_status_message = None
        return msg

    def _promote_tmp_to_final(self) -> None:
        if self._active_tmp_path is None or self.current_path is None:
            return
        try:
            if self._active_tmp_path.exists():
                os.replace(str(self._active_tmp_path), str(self.current_path))
        except Exception as e:
            self._pending_status_message = (
                f"录制分段提交失败: {self._active_tmp_path} -> {self.current_path}, 错误: {e}"
            )
        finally:
            self._active_tmp_path = None

    # 安全释放当前视频写入器。
    def _release_writer(self, promote_segment: bool = True) -> None:
        if self.writer:
            try:
                self.writer.release()
            except Exception:
                pass
            finally:
                self.writer = None

        if promote_segment:
            self._promote_tmp_to_final()
        else:
            if self._active_tmp_path is not None:
                try:
                    if self._active_tmp_path.exists():
                        self._active_tmp_path.unlink()
                except Exception:
                    pass
                finally:
                    self._active_tmp_path = None

        self._writer_size = None
        self._writer_fps = None

    # 按输出目标参数创建新的分段文件写入器。
    def _open_new_writer(self, output_size: Tuple[int, int], output_fps: int) -> Optional[Path]:
        self._release_writer(promote_segment=True)
        self.current_path = build_video_filename(self.prefix, self.format, self.output_dir)
        tmp_path = self.current_path.with_name(
            f"{self.current_path.stem}.tmp{self.current_path.suffix}"
        )
        self._active_tmp_path = tmp_path

        self.writer = cv2.VideoWriter(
            str(tmp_path),
            self._fourcc(),
            float(max(output_fps, 1)),
            output_size,
        )

        if not self.writer or not self.writer.isOpened():
            failed_path = self.current_path
            self._release_writer(promote_segment=False)
            self.current_path = None
            self.next_rotation_time = None
            self._pending_status_message = (
                f"录制器初始化失败，无法创建视频文件: {failed_path}"
            )
            return None

        self.next_rotation_time = self._rotation_trigger_time(datetime.now())
        self._writer_size = output_size
        self._writer_fps = max(1, int(output_fps))
        self.segment_index += 1
        return self.current_path

    # 写入一帧画面并在到时后自动切分新文件。
    def write(self, frame, output_size: Tuple[int, int], output_fps: int) -> Optional[Path]:
        if not self.is_recording:
            return None

        out_w, out_h = output_size
        out_w = max(1, int(out_w))
        out_h = max(1, int(out_h))
        normalized_size = (out_w, out_h)

        created_new_file = None
        now = datetime.now()

        # 首帧、写入参数变化或写入器异常时创建新文件，避免 FFmpeg 因参数不一致持续报错。
        needs_new_writer = self.writer is None
        if self.writer is not None:
            if self._writer_size != normalized_size or self._writer_fps != max(1, int(output_fps)):
                needs_new_writer = True

        if needs_new_writer:
            created_new_file = self._open_new_writer(output_size=normalized_size, output_fps=output_fps)

        if self.writer:
            frame_to_write = cv2.resize(frame, normalized_size, interpolation=cv2.INTER_LINEAR)
            self.writer.write(frame_to_write)
        else:
            self._pending_status_message = self._pending_status_message or "录制器不可用，当前帧未写入"

        # 在 90% 时完成本段并立刻开启下一段，降低收尾/切换导致的丢帧风险。
        if self.writer and self.next_rotation_time and now >= self.next_rotation_time:
            created_new_file = self._open_new_writer(output_size=normalized_size, output_fps=output_fps)

        return created_new_file
