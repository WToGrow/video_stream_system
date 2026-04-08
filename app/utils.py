from __future__ import annotations

from datetime import datetime
from pathlib import Path


def timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_video_filename(prefix: str, ext: str, output_dir: Path) -> Path:
    ext_clean = ext.lower().replace(".", "")
    return output_dir / f"{prefix}_{timestamp_str()}.{ext_clean}"
