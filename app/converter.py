from __future__ import annotations

from pathlib import Path

import ffmpeg


def convert_video_format(input_path: Path, output_path: Path) -> None:
    (
        ffmpeg
        .input(str(input_path))
        .output(str(output_path), vcodec="libx264", acodec="aac", movflags="+faststart")
        .overwrite_output()
        .run(quiet=True)
    )
