from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig
from .converter import convert_video_format
from .detector import HybridDetector
from .playback import PlaybackService
from .recording import TimedVideoRecorder
from .video_capture import CaptureSettings, VideoCaptureService


class VideoSystemWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = AppConfig()
        self.config.ensure_dirs()

        self.capture_service: Optional[VideoCaptureService] = None
        self.playback_service = PlaybackService()
        self.detector = HybridDetector(
            yolo_model_name=self.config.default_yolo_model,
            mode=self.config.default_model_mode,
        )
        self.recorder = TimedVideoRecorder(
            output_dir=self.config.output_dir,
            fmt=self.config.output_format,
            interval_minutes=self.config.recording_interval_minutes,
        )

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.playback_timer = QTimer(self)
        self.playback_timer.timeout.connect(self.update_playback_frame)

        self.last_status = "系统就绪"
        self.detect_enabled = True

        self._last_live_pixmap: Optional[QPixmap] = None
        self._last_playback_pixmap: Optional[QPixmap] = None

        self.setWindowTitle(self.config.app_name)
        self.resize(1360, 860)
        self._build_ui()
        self._apply_styles()
        self._load_camera_list()
        self._preload_models_on_startup()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(18, 14, 18, 14)
        root_layout.setSpacing(12)

        title = QLabel("视频流采集与处理系统")
        title.setAlignment(Qt.AlignCenter)
        title.setObjectName("titleLabel")
        root_layout.addWidget(title)

        content_layout = QGridLayout()
        content_layout.setHorizontalSpacing(14)
        content_layout.setVerticalSpacing(10)
        root_layout.addLayout(content_layout, stretch=1)

        self.live_label = QLabel("实时画面")
        self.live_label.setMinimumSize(420, 260)
        self.live_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.live_label.setAlignment(Qt.AlignCenter)
        self.live_label.setObjectName("videoPanel")

        self.playback_label = QLabel("回放画面")
        self.playback_label.setMinimumSize(420, 260)
        self.playback_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.playback_label.setAlignment(Qt.AlignCenter)
        self.playback_label.setObjectName("videoPanel")

        content_layout.addWidget(self.live_label, 0, 0)
        content_layout.addWidget(self.playback_label, 0, 1)
        content_layout.setColumnStretch(0, 1)
        content_layout.setColumnStretch(1, 1)
        content_layout.setRowStretch(0, 1)

        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(12)
        root_layout.addLayout(controls_layout)

        capture_group = QGroupBox("采集与参数")
        capture_layout = QGridLayout(capture_group)

        self.camera_combo = QComboBox()
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["1920x1080", "1280x720", "854x480"])
        self.fps_combo = QComboBox()
        self.fps_combo.addItems(["30", "25", "15"])

        self.model_mode_combo = QComboBox()
        self.model_mode_combo.addItems(["hybrid", "classic_all", "haar_face", "hog_person", "yolo"])
        self.model_mode_combo.setCurrentText(self.config.default_model_mode)

        self.yolo_model_combo = QComboBox()
        self.yolo_model_combo.addItems(self.config.yolo_model_candidates)
        self.yolo_model_combo.setCurrentText(self.config.default_yolo_model)

        self.apply_model_btn = QPushButton("应用模型")

        self.start_btn = QPushButton("启动摄像头")
        self.stop_btn = QPushButton("停止摄像头")
        self.detect_btn = QPushButton("关闭检测")

        capture_layout.addWidget(QLabel("摄像头:"), 0, 0)
        capture_layout.addWidget(self.camera_combo, 0, 1)
        capture_layout.addWidget(QLabel("分辨率:"), 1, 0)
        capture_layout.addWidget(self.resolution_combo, 1, 1)
        capture_layout.addWidget(QLabel("FPS:"), 2, 0)
        capture_layout.addWidget(self.fps_combo, 2, 1)
        capture_layout.addWidget(QLabel("算法模式:"), 3, 0)
        capture_layout.addWidget(self.model_mode_combo, 3, 1)
        capture_layout.addWidget(QLabel("YOLO版本:"), 4, 0)
        capture_layout.addWidget(self.yolo_model_combo, 4, 1)
        capture_layout.addWidget(self.apply_model_btn, 5, 0, 1, 2)
        capture_layout.addWidget(self.start_btn, 6, 0)
        capture_layout.addWidget(self.stop_btn, 6, 1)
        capture_layout.addWidget(self.detect_btn, 7, 0, 1, 2)

        record_group = QGroupBox("录制与转换")
        record_layout = QGridLayout(record_group)

        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 60)
        self.interval_spin.setValue(self.config.recording_interval_minutes)

        self.format_combo = QComboBox()
        self.format_combo.addItems(["mp4", "avi"])

        self.rec_start_btn = QPushButton("开始录制")
        self.rec_stop_btn = QPushButton("停止录制")
        self.convert_btn = QPushButton("格式转换")

        record_layout.addWidget(QLabel("分段间隔(分钟):"), 0, 0)
        record_layout.addWidget(self.interval_spin, 0, 1)
        record_layout.addWidget(QLabel("录制格式:"), 1, 0)
        record_layout.addWidget(self.format_combo, 1, 1)
        record_layout.addWidget(self.rec_start_btn, 2, 0)
        record_layout.addWidget(self.rec_stop_btn, 2, 1)
        record_layout.addWidget(self.convert_btn, 3, 0, 1, 2)

        playback_group = QGroupBox("视频回放")
        playback_layout = QGridLayout(playback_group)
        self.open_video_btn = QPushButton("打开视频")
        self.pause_btn = QPushButton("暂停/继续")
        self.stop_playback_btn = QPushButton("停止回放")

        playback_layout.addWidget(self.open_video_btn, 0, 0)
        playback_layout.addWidget(self.pause_btn, 0, 1)
        playback_layout.addWidget(self.stop_playback_btn, 1, 0, 1, 2)

        controls_layout.addWidget(capture_group, 1)
        controls_layout.addWidget(record_group, 1)
        controls_layout.addWidget(playback_group, 1)

        self.status_label = QLabel(self.last_status)
        self.status_label.setObjectName("statusLabel")
        root_layout.addWidget(self.status_label)

        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.detect_btn.clicked.connect(self.toggle_detection)
        self.apply_model_btn.clicked.connect(self.apply_model_selection)
        self.model_mode_combo.currentTextChanged.connect(self._update_model_widgets_state)

        self.rec_start_btn.clicked.connect(self.start_recording)
        self.rec_stop_btn.clicked.connect(self.stop_recording)
        self.convert_btn.clicked.connect(self.convert_video)

        self.open_video_btn.clicked.connect(self.open_video)
        self.pause_btn.clicked.connect(self.pause_video)
        self.stop_playback_btn.clicked.connect(self.stop_playback)

        self._update_model_widgets_state()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background-color: #0b1220; }
            QLabel#titleLabel { color: #f1f5f9; font-size: 26px; font-weight: 700; margin: 6px 0 10px 0; letter-spacing: 1px; }
            QLabel#videoPanel { background-color: #111827; color: #94a3b8; border: 1px solid #334155; border-radius: 12px; padding: 6px; }
            QGroupBox { color: #e2e8f0; background-color: #111a2e; border: 1px solid #334155; border-radius: 12px; margin-top: 12px; padding-top: 12px; font-weight: 700; }
            QGroupBox::title { left: 10px; padding: 0 6px; color: #cbd5e1; }
            QLabel { color: #e2e8f0; }
            QPushButton { background-color: #2563eb; color: #eff6ff; border: none; border-radius: 8px; padding: 8px 12px; font-weight: 600; }
            QPushButton:hover { background-color: #3b82f6; }
            QPushButton:pressed { background-color: #1d4ed8; }
            QComboBox, QSpinBox { background-color: #1f2937; color: #e5e7eb; border: 1px solid #334155; border-radius: 7px; padding: 6px; }
            QLabel#statusLabel { color: #93c5fd; font-size: 13px; background-color: #111827; border: 1px solid #243349; border-radius: 8px; padding: 8px 10px; }
            """
        )

    def _set_status(self, message: str) -> None:
        self.last_status = message
        self.status_label.setText(message)

    def _preload_models_on_startup(self) -> None:
        self._set_status("正在预加载算法模型，请稍候...")
        QApplication.processEvents()

        preload_results = self.detector.preload_yolo_models(self.config.yolo_model_candidates)
        success_count = sum(1 for ok in preload_results.values() if ok)
        total_count = len(self.config.yolo_model_candidates)

        # 应用一次当前选择，确保 yolo_enabled 状态与 UI 一致
        self.apply_model_selection(show_message_box=False)

        if total_count == 0:
            self._set_status("未配置YOLO候选模型，系统就绪")
            return

        if success_count == total_count:
            self._set_status(f"模型预加载完成：{success_count}/{total_count} 成功")
        elif success_count > 0:
            self._set_status(f"模型预加载部分成功：{success_count}/{total_count}，失败模型将自动降级")
        else:
            self._set_status("YOLO模型预加载失败，将使用传统算法，系统可继续运行")

    def _load_camera_list(self) -> None:
        self.camera_combo.clear()
        available = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(i)
                cap.release()
        if not available:
            self.camera_combo.addItem("无可用摄像头", -1)
            return
        for idx in available:
            self.camera_combo.addItem(f"Camera {idx}", idx)

    def _frame_to_pixmap(self, frame) -> QPixmap:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(image)

    @staticmethod
    def _scale_for_label(src: QPixmap, label: QLabel) -> QPixmap:
        return src.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)

    def _refresh_video_panels(self) -> None:
        if self._last_live_pixmap is not None:
            self.live_label.setPixmap(self._scale_for_label(self._last_live_pixmap, self.live_label))
        if self._last_playback_pixmap is not None:
            self.playback_label.setPixmap(self._scale_for_label(self._last_playback_pixmap, self.playback_label))

    def _update_model_widgets_state(self) -> None:
        mode = self.model_mode_combo.currentText().strip()
        self.yolo_model_combo.setEnabled(mode in {"hybrid", "yolo"})

    def apply_model_selection(self, show_message_box: bool = True) -> None:
        mode = self.model_mode_combo.currentText().strip()
        yolo_name = self.yolo_model_combo.currentText().strip()
        ok, message = self.detector.set_mode(mode, yolo_model_name=yolo_name)
        self._set_status(message)
        if show_message_box and not ok:
            QMessageBox.warning(self, "模型提示", message)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_video_panels()

    def start_camera(self) -> None:
        idx = self.camera_combo.currentData()
        if idx is None or idx < 0:
            QMessageBox.warning(self, "提示", "未检测到可用摄像头")
            return

        width, height = map(int, self.resolution_combo.currentText().split("x"))
        fps = int(self.fps_combo.currentText())

        settings = CaptureSettings(width=width, height=height, fps=fps)
        self.capture_service = VideoCaptureService(camera_index=idx, settings=settings)

        try:
            self.capture_service.open()
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))
            self.capture_service = None
            return

        self.timer.start(max(10, int(1000 / max(fps, 1))))
        self._set_status(f"摄像头已启动: {idx}, {width}x{height}@{fps}FPS")

    def stop_camera(self) -> None:
        self.timer.stop()
        if self.capture_service:
            self.capture_service.release()
            self.capture_service = None
        self.recorder.stop()
        self._last_live_pixmap = None
        self.live_label.clear()
        self.live_label.setText("实时画面")
        self._set_status("摄像头已停止")

    def toggle_detection(self) -> None:
        self.detect_enabled = not self.detect_enabled
        self.detect_btn.setText("关闭检测" if self.detect_enabled else "开启检测")
        self._set_status("已开启智能检测" if self.detect_enabled else "已关闭智能检测")

    def start_recording(self) -> None:
        self.recorder.interval_minutes = self.interval_spin.value()
        self.recorder.format = self.format_combo.currentText()
        self.recorder.start()
        self._set_status(f"开始录制，分段={self.recorder.interval_minutes}分钟，格式={self.recorder.format}")

    def stop_recording(self) -> None:
        self.recorder.stop()
        self._set_status("录制已停止")

    def update_frame(self) -> None:
        if not self.capture_service:
            return

        ok, frame = self.capture_service.read()
        if not ok:
            self._set_status("读取摄像头画面失败")
            return

        if self.detect_enabled:
            detections = self.detector.detect(frame)
            frame = self.detector.draw_detections(frame, detections)

        actual_fps = int(self.fps_combo.currentText())
        new_file = self.recorder.write(frame, actual_fps)
        if new_file is not None:
            self._set_status(f"新录制文件: {new_file}")

        self._last_live_pixmap = self._frame_to_pixmap(frame)
        self.live_label.setPixmap(self._scale_for_label(self._last_live_pixmap, self.live_label))

    def open_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            str(self.config.output_dir),
            "Video Files (*.mp4 *.avi *.mkv *.mov)",
        )
        if not file_path:
            return

        try:
            self.playback_service.open(Path(file_path))
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))
            return

        self.playback_timer.start(33)
        self._set_status(f"开始回放: {file_path}")

    def pause_video(self) -> None:
        paused = self.playback_service.toggle_pause()
        self._set_status("回放已暂停" if paused else "回放继续")

    def stop_playback(self) -> None:
        self.playback_timer.stop()
        self.playback_service.release()
        self._last_playback_pixmap = None
        self.playback_label.clear()
        self.playback_label.setText("回放画面")
        self._set_status("回放已停止")

    def update_playback_frame(self) -> None:
        ok, frame = self.playback_service.read_frame()
        if not ok:
            return
        self._last_playback_pixmap = self._frame_to_pixmap(frame)
        self.playback_label.setPixmap(self._scale_for_label(self._last_playback_pixmap, self.playback_label))

    def convert_video(self) -> None:
        input_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择待转换文件",
            str(self.config.output_dir),
            "Video Files (*.mp4 *.avi *.mkv *.mov)",
        )
        if not input_path:
            return

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存转换后文件",
            str(self.config.output_dir / "converted_output.mp4"),
            "MP4 Files (*.mp4);;AVI Files (*.avi)",
        )
        if not output_path:
            return

        try:
            convert_video_format(Path(input_path), Path(output_path))
            self._set_status(f"格式转换成功: {output_path}")
        except Exception as e:
            QMessageBox.critical(self, "转换失败", str(e))

    def closeEvent(self, event) -> None:
        self.stop_camera()
        self.stop_playback()
        super().closeEvent(event)


def run() -> None:
    app = QApplication(sys.argv)
    window = VideoSystemWindow()
    window.show()
    sys.exit(app.exec_())
