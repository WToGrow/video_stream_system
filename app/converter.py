from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional

import ffmpeg


def _tmp_path_for(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")


def _probe_duration_seconds(input_path: Path) -> Optional[float]:
    try:
        info = ffmpeg.probe(str(input_path))
        fmt = info.get("format", {}) if isinstance(info, dict) else {}
        duration_text = fmt.get("duration")
        if duration_text is None:
            return None
        duration = float(duration_text)
        return duration if duration > 0 else None
    except Exception:
        return None


def _build_output_kwargs() -> dict:
    # 强制重编码，提升兼容性；通过 veryfast + 较高 CRF 换取更快速度。
    return {
        "vcodec": "libx264",
        "acodec": "aac",
        "preset": "veryfast",
        "crf": 28,
        "movflags": "+faststart",
    }


# 使用 FFmpeg 将视频转换为目标格式并覆盖输出文件（原子提交）。
def convert_video_format(input_path: Path, output_path: Path) -> None:
    output_path = Path(output_path)
    tmp_output_path = _tmp_path_for(output_path)
    try:
        (
            ffmpeg.input(str(input_path))
            .output(str(tmp_output_path), **_build_output_kwargs())
            .overwrite_output()
            .run(quiet=True)
        )

        os.replace(str(tmp_output_path), str(output_path))
    except ffmpeg.Error as e:
        try:
            if tmp_output_path.exists():
                tmp_output_path.unlink()
        except Exception:
            pass

        stderr = ""
        try:
            stderr = e.stderr.decode("utf-8", errors="ignore") if e.stderr else ""
        except Exception:
            stderr = str(e)
        msg = stderr.strip() or str(e)
        raise RuntimeError(f"FFmpeg 转换失败: {msg}") from e
    except Exception as e:
        try:
            if tmp_output_path.exists():
                tmp_output_path.unlink()
        except Exception:
            pass
        raise RuntimeError(f"视频转换失败: {e}") from e


# 用于后台线程执行，支持取消并清理临时文件。
def convert_video_format_cancellable(
    input_path: Path,
    output_path: Path,
    is_cancelled: Callable[[], bool],
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> tuple[bool, str]:
    output_path = Path(output_path)
    tmp_output_path = _tmp_path_for(output_path)
    process = None

    total_duration = _probe_duration_seconds(Path(input_path))

    def _emit_progress(percent: int, text: str) -> None:
        if on_progress is None:
            return
        try:
            on_progress(max(0, min(100, int(percent))), text)
        except Exception:
            pass

    try:
        process = (
            ffmpeg.input(str(input_path))
            .output(str(tmp_output_path), **_build_output_kwargs())
            .global_args("-progress", "pipe:2", "-nostats")
            .overwrite_output()
            .run_async(pipe_stderr=True, pipe_stdout=True)
        )

        _emit_progress(0, "正在分析并开始转换...")

        while True:
            if is_cancelled():
                try:
                    process.terminate()
                except Exception:
                    pass
                try:
                    process.wait(timeout=2)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass
                try:
                    if tmp_output_path.exists():
                        tmp_output_path.unlink()
                except Exception:
                    pass
                return False, "格式转换已取消"

            line = b""
            try:
                if process.stderr is not None:
                    line = process.stderr.readline()
            except Exception:
                line = b""

            if line:
                text = line.decode("utf-8", errors="ignore").strip()
                if text.startswith("out_time_ms="):
                    try:
                        out_time_ms = int(text.split("=", 1)[1].strip())
                        if total_duration and total_duration > 0:
                            percent = int((out_time_ms / 1_000_000.0) / total_duration * 100)
                            _emit_progress(percent, f"格式转换中... {max(0, min(100, percent))}%")
                        else:
                            _emit_progress(0, "格式转换中...")
                    except Exception:
                        pass
                elif text == "progress=end":
                    _emit_progress(100, "格式转换即将完成...")

            ret = process.poll()
            if ret is not None:
                if ret == 0:
                    os.replace(str(tmp_output_path), str(output_path))
                    _emit_progress(100, "格式转换完成")
                    return True, f"格式转换成功: {output_path}"

                stderr_data = b""
                try:
                    stderr_data = process.stderr.read() if process.stderr else b""
                except Exception:
                    pass
                msg = stderr_data.decode("utf-8", errors="ignore").strip() or f"退出码: {ret}"
                try:
                    if tmp_output_path.exists():
                        tmp_output_path.unlink()
                except Exception:
                    pass
                return False, f"FFmpeg 转换失败: {msg}"

            time.sleep(0.05)

    except Exception as e:
        try:
            if process is not None and process.poll() is None:
                process.kill()
        except Exception:
            pass
        try:
            if tmp_output_path.exists():
                tmp_output_path.unlink()
        except Exception:
            pass
        return False, f"视频转换失败: {e}"
