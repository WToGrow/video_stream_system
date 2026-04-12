from __future__ import annotations

from datetime import datetime
from pathlib import Path


# 生成当前时间戳字符串用于文件命名。
def timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# 按前缀与扩展名拼接输出视频文件路径。
def build_video_filename(prefix: str, ext: str, output_dir: Path) -> Path:
    ext_clean = ext.lower().replace(".", "")
    return output_dir / f"{prefix}_{timestamp_str()}.{ext_clean}"
