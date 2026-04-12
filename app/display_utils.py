from __future__ import annotations

from typing import Optional


def format_seconds(total_seconds: int) -> str:
    total_seconds = max(0, int(total_seconds))
    mm, ss = divmod(total_seconds, 60)
    hh, mm = divmod(mm, 60)
    if hh > 0:
        return f"{hh:02d}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


def format_resolution(width: Optional[int], height: Optional[int]) -> str:
    if width is None or height is None:
        return "--"
    return f"{int(width)}x{int(height)}"


def format_fps(fps: Optional[float]) -> str:
    if fps is None:
        return "--"
    return f"{fps:.1f}"
