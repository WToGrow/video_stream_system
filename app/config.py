from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class AppConfig:
    app_name: str = "视频流采集与处理系统"
    default_camera_index: int = 0
    default_width: int = 1280
    default_height: int = 720
    default_fps: int = 30
    output_dir: Path = Path("outputs")
    yolo_dir: Path = Path("yolo")
    recording_interval_minutes: int = 1
    output_format: str = "mp4"

    # 多模型支持
    default_model_mode: str = "yolo"
    default_yolo_model: str = "yolov8n.pt"
    yolo_model_candidates: List[str] = field(
        default_factory=lambda: ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"]
    )

    # 创建运行所需的输出与模型目录。
    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.yolo_dir.mkdir(parents=True, exist_ok=True)
