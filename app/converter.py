from __future__ import annotations

from pathlib import Path

import ffmpeg


# 使用 FFmpeg 将视频转换为目标格式并覆盖输出文件。
def convert_video_format(input_path: Path, output_path: Path) -> None:
    (
        ffmpeg
        .input(str(input_path))
        .output(str(output_path), vcodec="libx264", acodec="aac", movflags="+faststart")
        .overwrite_output()
        .run(quiet=True)
    )
