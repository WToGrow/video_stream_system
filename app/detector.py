from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
except Exception:
    torch = None

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


@dataclass
class Detection:
    label: str
    confidence: float
    box: Tuple[int, int, int, int]


class HybridDetector:
    """
    支持多模型切换：
    - 传统模型：haar_face、hog_person、classic_all
    - YOLO 系列：yolo（结合 yolo_model_name）
    # - hybrid：classic_all + yolo（已下线，仅保留注释）
    """

    # 执行检测器相关功能逻辑。
    def __init__(
        self,
        yolo_model_name: str = "yolov8n.pt",
        mode: str = "yolo",
        yolo_dir: Path | str = Path("yolo"),
        normalize_classic_confidence: bool = True,
    ) -> None:
        self.yolo_model_name = yolo_model_name
        self.mode = mode
        self.yolo_dir = Path(yolo_dir)
        self.yolo_dir.mkdir(parents=True, exist_ok=True)
        self.normalize_classic_confidence = normalize_classic_confidence

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.vehicle_labels = {"car", "bus", "truck", "motorcycle"}
        self._yolo_classes = [0, 2, 3, 5, 7]  # person/car/motorcycle/bus/truck (COCO)
        # self._yolo_imgsz = 640

        # 自动选择推理设备：优先 GPU
        self.device = "cpu"
        if torch is not None and torch.cuda.is_available():
            self.device = "cuda:0"

        # 多模型缓存，避免切换时重复加载/下载
        self.yolo_models: Dict[str, object] = {}
        self.yolo_enabled = False

        self._load_yolo_if_needed(force=False)

    def get_runtime_device(self) -> str:
        return self.device

    def preload_yolo_models(self, model_names: List[str]) -> Dict[str, bool]:
        """启动时预加载/预下载模型，返回各模型加载结果。"""
        results: Dict[str, bool] = {}
        for name in model_names:
            name = (name or "").strip()
            if not name:
                continue
            results[name] = self._load_specific_yolo_model(name)
        return results

    def _resolve_model_path(self, model_name: str) -> Path:
        return self.yolo_dir / model_name

    def _load_specific_yolo_model(self, model_name: str) -> bool:
        if YOLO is None:
            return False
        if model_name in self.yolo_models:
            return True

        model_path = self._resolve_model_path(model_name)

        # 1) 优先从 yolo/ 下加载
        if model_path.exists():
            try:
                model = YOLO(str(model_path))
                try:
                    model.to(self.device)
                except Exception:
                    pass
                self.yolo_models[model_name] = model
                return True
            except Exception:
                return False

        # 2) 本地不存在时，触发官方下载
        #    说明：传入标准模型名（如 yolov8n.pt）会由 ultralytics 自动下载。
        try:
            downloaded_model = YOLO(model_name)

            # 获取实际下载路径
            downloaded_path: Optional[Path] = None
            candidate = getattr(downloaded_model, "ckpt_path", None)
            if candidate:
                downloaded_path = Path(str(candidate))

            # 若可定位下载源文件，则复制到 yolo/ 目录，确保后续统一从 yolo/ 加载
            if downloaded_path is not None and downloaded_path.exists():
                model_path.write_bytes(downloaded_path.read_bytes())
            elif Path(model_name).exists():
                model_path.write_bytes(Path(model_name).read_bytes())

            # 统一使用 yolo/ 路径重新加载
            final_load_path = model_path if model_path.exists() else Path(model_name)
            model = YOLO(str(final_load_path))
            try:
                model.to(self.device)
            except Exception:
                pass
            self.yolo_models[model_name] = model
            return True
        except Exception:
            return False

    def set_mode(self, mode: str, yolo_model_name: Optional[str] = None) -> Tuple[bool, str]:
        self.mode = mode
        if yolo_model_name:
            self.yolo_model_name = yolo_model_name

        ok = self._load_yolo_if_needed(force=False)

        if self._uses_yolo(self.mode):
            if ok:
                local_path = self._resolve_model_path(self.yolo_model_name)
                used_path = str(local_path) if local_path.exists() else self.yolo_model_name
                return True, f"已切换到模型: {self.mode} ({used_path})，设备: {self.device}"
            return (
                False,
                f"YOLO模型不可用（{self.yolo_model_name}），已降级为传统检测。",
            )

        return True, f"已切换到模型: {self.mode}"

    def _uses_yolo(self, mode: str) -> bool:
        # Hybrid 模式已下线，仅保留注释说明原逻辑。
        # return mode in {"yolo", "hybrid"}
        return mode in {"yolo"}

    def _load_yolo_if_needed(self, force: bool = False) -> bool:
        if not self._uses_yolo(self.mode):
            self.yolo_enabled = False
            return True

        if YOLO is None:
            self.yolo_enabled = False
            return False

        if force:
            self.yolo_models.pop(self.yolo_model_name, None)

        ok = self._load_specific_yolo_model(self.yolo_model_name)
        self.yolo_enabled = ok
        return ok

    @staticmethod
    def _normalize_scores(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        s_min = float(np.min(scores))
        s_max = float(np.max(scores))
        if s_max - s_min < 1e-9:
            return np.full_like(scores, 0.5, dtype=np.float32)
        normalized = (scores - s_min) / (s_max - s_min)
        return normalized.astype(np.float32)

    def _detect_face(self, frame: np.ndarray) -> List[Detection]:
        detections: List[Detection] = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # OpenCV 4.x 可返回 rejectLevels 与 levelWeights，用于表示候选强度。
        # 某些构建环境可能不支持 outputRejectLevels 参数，因此保留兼容回退。
        faces = []
        face_scores = np.array([], dtype=np.float32)
        try:
            faces, _, level_weights = self.face_cascade.detectMultiScale3(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                outputRejectLevels=True,
            )
            face_scores = np.array(level_weights, dtype=np.float32).reshape(-1)
        except Exception:
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            face_scores = np.ones(len(faces), dtype=np.float32)

        if self.normalize_classic_confidence:
            confs = self._normalize_scores(face_scores)
        else:
            confs = face_scores

        for i, (x, y, w, h) in enumerate(faces):
            conf = float(confs[i]) if i < len(confs) else 0.0
            detections.append(Detection("face", conf, (x, y, x + w, y + h)))
        return detections

    def _detect_hog_person(self, frame: np.ndarray) -> List[Detection]:
        detections: List[Detection] = []
        rects, weights = self.hog.detectMultiScale(
            frame, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        weight_scores = np.array(weights, dtype=np.float32).reshape(-1)
        if self.normalize_classic_confidence:
            confs = self._normalize_scores(weight_scores)
        else:
            confs = weight_scores

        for i, (x, y, w, h) in enumerate(rects):
            conf = float(confs[i]) if i < len(confs) else 0.0
            detections.append(Detection("person", conf, (x, y, x + w, y + h)))
        return detections

    def _detect_yolo(self, frame: np.ndarray) -> List[Detection]:
        detections: List[Detection] = []
        if not self.yolo_enabled:
            return detections

        model = self.yolo_models.get(self.yolo_model_name)
        if model is None:
            return detections

        infer_kwargs = {
            "verbose": False,
            "device": self.device,
            # "imgsz": self._yolo_imgsz,
            "classes": self._yolo_classes,
        }
        # if self.device.startswith("cuda"):
        #     infer_kwargs["half"] = True

        results = model(frame, **infer_kwargs)
        for result in results:
            names: Dict[int, str] = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = names.get(cls_id, str(cls_id))
                if label in self.vehicle_labels or label == "person":
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    detections.append(Detection(label, conf, (x1, y1, x2, y2)))
        return detections

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if self.mode == "haar_face":
            return self._detect_face(frame)

        if self.mode == "hog_person":
            return self._detect_hog_person(frame)

        if self.mode == "classic_all":
            return self._detect_face(frame) + self._detect_hog_person(frame)

        if self.mode == "yolo":
            return self._detect_yolo(frame)

        # return self._detect_face(frame) + self._detect_hog_person(frame) + self._detect_yolo(frame)
        return self._detect_yolo(frame)

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        canvas = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = (0, 255, 0) if det.label == "face" else (0, 180, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                canvas,
                f"{det.label}:{det.confidence:.2f}",
                (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        return canvas
