from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional

import cv2
from PyQt5.QtCore import QEvent, QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig
from .converter import convert_video_format
from .detector import HybridDetector
from .playback import PlaybackService
from .recording import TimedVideoRecorder
from .styles import MAIN_WINDOW_QSS
from .ui_components import CollapsibleSection, FullscreenViewer
from .video_capture import CaptureSettings, VideoCaptureService


class VideoSystemWindow(QMainWindow):
    # Windows 设备变更消息：设备到达或移除。
    WM_DEVICECHANGE = 0x0219
    DBT_DEVICEARRIVAL = 0x8000
    DBT_DEVICEREMOVECOMPLETE = 0x8004

    # 执行主窗口对应的界面或业务逻辑。
    # 执行对应功能逻辑。
    def __init__(self) -> None:
        super().__init__()
        self.config = AppConfig()
        self.config.ensure_dirs()

        self.capture_service: Optional[VideoCaptureService] = None
        self.playback_service = PlaybackService()
        self.detector = HybridDetector(
            yolo_model_name=self.config.default_yolo_model,
            mode=self.config.default_model_mode,
            yolo_dir=self.config.yolo_dir,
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
        self.playback_detect_enabled = False

        self._target_width, self._target_height = map(int, self.resolution_combo.currentText().split("x")) if hasattr(self, "resolution_combo") else (1280, 720)
        self._target_fps = int(self.fps_combo.currentText()) if hasattr(self, "fps_combo") else 30
        self._live_width: Optional[int] = None
        self._live_height: Optional[int] = None
        self._live_fps: Optional[float] = None
        self._fps_last_tick = perf_counter()
        self._fps_frame_count = 0
        self._user_is_dragging_slider = False
        self._playback_controls_visible = True

        self.playback_hover_hide_timer = QTimer(self)
        self.playback_hover_hide_timer.setSingleShot(True)
        self.playback_hover_hide_timer.setInterval(1200)
        self.playback_hover_hide_timer.timeout.connect(self._hide_playback_controls_if_playing)

        self._camera_refresh_timer = QTimer(self)
        self._camera_refresh_timer.setSingleShot(True)
        self._camera_refresh_timer.setInterval(600)
        self._camera_refresh_timer.timeout.connect(self._load_camera_list)

        self._last_live_pixmap: Optional[QPixmap] = None
        self._last_playback_pixmap: Optional[QPixmap] = None

        self.live_fullscreen_viewer = FullscreenViewer("实时画面全屏（Esc退出）")
        self.playback_fullscreen_viewer = FullscreenViewer("回放画面全屏（Esc退出）")

        self.setWindowTitle(self.config.app_name)
        self.resize(1380, 900)
        self._build_ui()
        self._apply_styles()
        self._load_camera_list()
        self._preload_models_on_startup()
        self._update_action_states()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 8, 12, 10)
        root_layout.setSpacing(8)

        title = QLabel("视频流采集与处理系统")
        title.setAlignment(Qt.AlignCenter)
        title.setObjectName("titleLabel")
        root_layout.addWidget(title)

        video_row = QHBoxLayout()
        video_row.setSpacing(10)
        root_layout.addLayout(video_row, 1)

        live_video_container, self.live_label, self.live_fullscreen_btn = self._build_video_panel_with_corner_btn("实时画面")
        playback_video_container, self.playback_label, self.playback_fullscreen_btn = self._build_playback_video_panel()
        video_row.addWidget(live_video_container, 1)
        video_row.addWidget(playback_video_container, 1)

        controls_container = QWidget()
        controls_layout = QHBoxLayout(controls_container)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(8)

        capture_content = self._build_capture_content()
        model_content = self._build_model_content()
        record_content = self._build_record_content()

        controls_layout.addWidget(capture_content, 1)
        controls_layout.addWidget(model_content, 1)
        controls_layout.addWidget(record_content, 1)

        self.controls_section = CollapsibleSection("功能控制面板", controls_container, expanded=True)
        root_layout.addWidget(self.controls_section)

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.setSpacing(8)

        self.status_label = QLabel(self.last_status)
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        footer_row.addWidget(self.status_label, 1)
        footer_row.addStretch(1)
        root_layout.addLayout(footer_row)

        self.playback_label.installEventFilter(self)
        self.playback_overlay.installEventFilter(self)
        self.playback_seek_slider.installEventFilter(self)
        self.back_btn.installEventFilter(self)
        self.play_pause_btn.installEventFilter(self)
        self.forward_btn.installEventFilter(self)
        self.open_video_btn.installEventFilter(self)

        self._connect_signals()
        self._apply_corner_icons()
        self._update_model_widgets_state()
        self._set_playback_controls_visible(False)
        self._update_target_video_metrics()

    def _build_video_panel_with_corner_btn(self, label_text: str) -> tuple[QWidget, QLabel, QPushButton]:
        container = QWidget()
        layout = QGridLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        video_label = QLabel(label_text)
        video_label.setObjectName("videoPanel")
        video_label.setMinimumSize(620, 380)
        video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        video_label.setAlignment(Qt.AlignCenter)

        fullscreen_btn = QPushButton("")
        fullscreen_btn.setObjectName("cornerFullscreenBtn")
        fullscreen_btn.setFixedSize(34, 30)
        fullscreen_btn.setToolTip("全屏")

        layout.addWidget(video_label, 0, 0)
        layout.addWidget(fullscreen_btn, 0, 0, alignment=Qt.AlignRight | Qt.AlignBottom)
        return container, video_label, fullscreen_btn

    def _build_playback_video_panel(self) -> tuple[QWidget, QLabel, QPushButton]:
        container, video_label, fullscreen_btn = self._build_video_panel_with_corner_btn("回放画面")
        layout = container.layout()

        self.playback_overlay = QWidget()
        self.playback_overlay.setObjectName("playbackOverlay")
        overlay_layout = QVBoxLayout(self.playback_overlay)
        overlay_layout.setContentsMargins(12, 6, 12, 8)
        overlay_layout.setSpacing(6)

        self.playback_progress_label = QLabel("00:00 / 00:00")
        self.playback_progress_label.setObjectName("playbackProgressLabel")
        self.playback_progress_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.playback_seek_slider = QSlider(Qt.Horizontal)
        self.playback_seek_slider.setObjectName("playbackSeekSlider")
        self.playback_seek_slider.setRange(0, 0)
        self.playback_seek_slider.setSingleStep(1)
        self.playback_seek_slider.setPageStep(10)

        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(10)
        controls_row.setAlignment(Qt.AlignCenter)

        self.back_btn = QToolButton()
        self.back_btn.setObjectName("playbackIconBtn")
        self.back_btn.setToolTip("快退10秒")

        self.play_pause_btn = QToolButton()
        self.play_pause_btn.setObjectName("playbackIconBtn")
        self.play_pause_btn.setToolTip("播放/暂停")

        self.forward_btn = QToolButton()
        self.forward_btn.setObjectName("playbackIconBtn")
        self.forward_btn.setToolTip("快进10秒")

        self.playback_detect_btn = QToolButton()
        self.playback_detect_btn.setObjectName("playbackAuxBtn")
        self.playback_detect_btn.setCheckable(True)
        self.playback_detect_btn.setToolTip("回放启用")

        self.open_video_btn = QToolButton()
        self.open_video_btn.setObjectName("playbackAuxBtn")
        self.open_video_btn.setToolTip("打开视频")

        self.export_detected_btn = QToolButton()
        self.export_detected_btn.setObjectName("playbackAuxBtn")
        self.export_detected_btn.setToolTip("导出检测结果视频")

        self.stop_playback_icon_btn = QToolButton(container)
        self.stop_playback_icon_btn.setObjectName("playbackCloseBtn")
        self.stop_playback_icon_btn.setToolTip("结束回放")
        self.stop_playback_icon_btn.setText("✕")
        self.stop_playback_icon_btn.setVisible(False)

        controls_row.addWidget(self.playback_detect_btn)
        controls_row.addWidget(self.back_btn)
        controls_row.addWidget(self.play_pause_btn)
        controls_row.addWidget(self.forward_btn)
        controls_row.addWidget(self.open_video_btn)
        controls_row.addWidget(self.export_detected_btn)

        overlay_layout.addWidget(self.playback_progress_label)
        overlay_layout.addWidget(self.playback_seek_slider)
        overlay_layout.addLayout(controls_row)

        self.big_play_btn = QToolButton(container)
        self.big_play_btn.setObjectName("playbackBigPlayBtn")
        self.big_play_btn.setToolTip("播放")

        layout.addWidget(self.playback_overlay, 0, 0, alignment=Qt.AlignBottom)
        layout.addWidget(self.big_play_btn, 0, 0, alignment=Qt.AlignCenter)
        layout.addWidget(self.stop_playback_icon_btn, 0, 0, alignment=Qt.AlignTop | Qt.AlignRight)
        return container, video_label, fullscreen_btn

    def _build_capture_content(self) -> QWidget:
        w = QGroupBox("采集参数")
        w.setObjectName("controlCard")
        lay = QGridLayout(w)
        lay.setContentsMargins(12, 14, 12, 12)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(8)

        self.camera_combo = QComboBox()
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["1920x1080", "1280x720", "854x480"])
        self.fps_combo = QComboBox()
        self.fps_combo.addItems(["30", "25", "15"])

        self.start_btn = QPushButton("启动摄像头")
        self.stop_btn = QPushButton("停止摄像头")
        self.detect_btn = QPushButton("关闭检测")

        camera_btn_row = QWidget()
        camera_btn_layout = QHBoxLayout(camera_btn_row)
        camera_btn_layout.setContentsMargins(0, 0, 0, 0)
        camera_btn_layout.setSpacing(10)
        camera_btn_layout.addWidget(self.start_btn, 1)
        camera_btn_layout.addWidget(self.stop_btn, 1)

        camera_label = QLabel("摄像头")
        camera_label.setObjectName("formLabel")
        resolution_label = QLabel("分辨率")
        resolution_label.setObjectName("formLabel")
        fps_label = QLabel("FPS")
        fps_label.setObjectName("formLabel")

        lay.addWidget(camera_label, 0, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.camera_combo, 0, 1)
        lay.addWidget(resolution_label, 1, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.resolution_combo, 1, 1)
        lay.addWidget(fps_label, 2, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.fps_combo, 2, 1)
        lay.addWidget(camera_btn_row, 3, 0, 1, 2)
        lay.addWidget(self.detect_btn, 4, 0, 1, 2)
        lay.setColumnStretch(0, 1)
        lay.setColumnStretch(1, 2)
        return w

    def _build_model_content(self) -> QWidget:
        w = QGroupBox("检测模型")
        w.setObjectName("controlCard")
        lay = QGridLayout(w)
        lay.setContentsMargins(12, 14, 12, 12)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(8)

        self.model_mode_combo = QComboBox()
        # 已下线 Hybrid 模式，仅保留传统模式与 YOLO 模式。
        # self.model_mode_combo.addItems(["hybrid", "classic_all", "haar_face", "hog_person", "yolo"])
        self.model_mode_combo.addItems(["yolo", "classic_all", "haar_face", "hog_person"])
        self.model_mode_combo.setCurrentText(self.config.default_model_mode)
        if self.model_mode_combo.currentText().strip() == "":
            self.model_mode_combo.setCurrentText("yolo")
        self.yolo_model_combo = QComboBox()
        self.yolo_model_combo.addItems(self.config.yolo_model_candidates)
        self.yolo_model_combo.setCurrentText(self.config.default_yolo_model)
        self.apply_model_btn = QPushButton("应用模型")

        model_mode_label = QLabel("算法模式")
        model_mode_label.setObjectName("formLabel")
        yolo_version_label = QLabel("YOLO版本")
        yolo_version_label.setObjectName("formLabel")

        lay.addWidget(model_mode_label, 0, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.model_mode_combo, 0, 1)
        lay.addWidget(yolo_version_label, 1, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.yolo_model_combo, 1, 1)
        lay.addWidget(self.apply_model_btn, 2, 0, 1, 2)
        lay.setColumnStretch(0, 1)
        lay.setColumnStretch(1, 2)
        return w

    def _build_record_content(self) -> QWidget:
        w = QGroupBox("录制与转换")
        w.setObjectName("controlCard")
        lay = QGridLayout(w)
        lay.setContentsMargins(12, 14, 12, 12)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(10)

        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 60)
        self.interval_spin.setValue(self.config.recording_interval_minutes)
        self.format_combo = QComboBox()
        self.format_combo.addItems(["mp4", "avi"])
        self.record_prefix_input = QLineEdit()
        self.record_prefix_input.setPlaceholderText("例如: video")
        self.record_prefix_input.setText("video")

        self.rec_start_btn = QPushButton("开始录制")
        self.rec_stop_btn = QPushButton("停止录制")
        self.convert_btn = QPushButton("格式转换")

        record_btn_row = QWidget()
        record_btn_layout = QHBoxLayout(record_btn_row)
        record_btn_layout.setContentsMargins(0, 0, 0, 0)
        record_btn_layout.setSpacing(10)
        record_btn_layout.addWidget(self.rec_start_btn, 1)
        record_btn_layout.addWidget(self.rec_stop_btn, 1)

        segment_label = QLabel("分段(分钟)")
        segment_label.setObjectName("formLabel")
        format_label = QLabel("格式")
        format_label.setObjectName("formLabel")
        prefix_label = QLabel("文件前缀")
        prefix_label.setObjectName("formLabel")

        lay.addWidget(segment_label, 0, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.interval_spin, 0, 1)
        lay.addWidget(format_label, 1, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.format_combo, 1, 1)
        lay.addWidget(prefix_label, 2, 0, alignment=Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.record_prefix_input, 2, 1)
        lay.addWidget(record_btn_row, 3, 0, 1, 2)
        lay.addWidget(self.convert_btn, 4, 0, 1, 2)
        lay.setColumnStretch(0, 1)
        lay.setColumnStretch(1, 2)
        return w

    def _connect_signals(self) -> None:
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.camera_combo.currentIndexChanged.connect(self.on_camera_selection_changed)
        self.detect_btn.clicked.connect(self.toggle_detection)
        self.apply_model_btn.clicked.connect(self.apply_model_selection)
        self.model_mode_combo.currentTextChanged.connect(self._update_model_widgets_state)
        self.resolution_combo.currentTextChanged.connect(lambda _: self._update_target_video_metrics())
        self.fps_combo.currentTextChanged.connect(lambda _: self._update_target_video_metrics())

        self.rec_start_btn.clicked.connect(self.start_recording)
        self.rec_stop_btn.clicked.connect(self.stop_recording)
        self.convert_btn.clicked.connect(self.convert_video)

        self.open_video_btn.clicked.connect(self.open_video)
        self.stop_playback_icon_btn.clicked.connect(self.stop_playback)
        self.playback_seek_slider.sliderPressed.connect(self.on_seek_slider_pressed)
        self.playback_seek_slider.sliderReleased.connect(self.seek_playback_from_slider)
        self.back_btn.clicked.connect(lambda: self.seek_playback_relative(-10))
        self.play_pause_btn.clicked.connect(self.pause_video)
        self.forward_btn.clicked.connect(lambda: self.seek_playback_relative(10))
        self.playback_detect_btn.toggled.connect(self.toggle_playback_detection)
        self.big_play_btn.clicked.connect(self.pause_video)
        self.export_detected_btn.clicked.connect(self.export_detected_video)

        self.live_fullscreen_btn.clicked.connect(self.show_live_fullscreen)
        self.playback_fullscreen_btn.clicked.connect(self.show_playback_fullscreen)


    def _apply_corner_icons(self) -> None:
        max_icon = self.style().standardIcon(QStyle.SP_TitleBarMaxButton)
        self.live_fullscreen_btn.setIcon(max_icon)
        self.playback_fullscreen_btn.setIcon(max_icon)

        self.back_btn.setText("⏪")
        self.forward_btn.setText("⏩")
        self.open_video_btn.setText("⤴")
        self.export_detected_btn.setText("⬇")
        self.playback_detect_btn.setText("测")
        self._update_playback_visual_state()

    def _apply_styles(self) -> None:
        self.setStyleSheet(MAIN_WINDOW_QSS)

    @staticmethod
    def _format_seconds(total_seconds: int) -> str:
        total_seconds = max(0, int(total_seconds))
        mm, ss = divmod(total_seconds, 60)
        hh, mm = divmod(mm, 60)
        if hh > 0:
            return f"{hh:02d}:{mm:02d}:{ss:02d}"
        return f"{mm:02d}:{ss:02d}"

    def _set_playback_controls_visible(self, visible: bool) -> None:
        if self._playback_controls_visible == visible:
            return
        self._playback_controls_visible = visible
        self.playback_overlay.setVisible(visible)

    def _update_big_play_button_visibility(self) -> None:
        has_playback = self.playback_service.cap is not None
        paused = self.playback_service.paused if has_playback else True
        should_show = has_playback and paused
        self.big_play_btn.setVisible(should_show)

    def _update_playback_visual_state(self) -> None:
        paused = self.playback_service.paused if self.playback_service.cap is not None else True
        self.play_pause_btn.setText("▶" if paused else "⏸")
        self.big_play_btn.setText("▶")
        self._update_big_play_button_visibility()

    def _format_resolution(self, width: Optional[int], height: Optional[int]) -> str:
        if width is None or height is None:
            return "--"
        return f"{int(width)}x{int(height)}"

    def _format_fps(self, fps: Optional[float]) -> str:
        if fps is None:
            return "--"
        return f"{fps:.1f}"

    def _refresh_status_label(self) -> None:
        live_res = self._format_resolution(self._live_width, self._live_height)
        live_fps = self._format_fps(self._live_fps)
        target_res = self._format_resolution(self._target_width, self._target_height)
        target_fps = self._format_fps(float(self._target_fps))
        full_text = (
            f"{self.last_status}"
            f" | 实时分辨率: {live_res}"
            f" ； 实时FPS: {live_fps}"
            f" | 目标分辨率: {target_res}"
            f" ； 目标FPS: {target_fps}"
        )
        self.status_label.setText(full_text)

    def _set_status(self, message: str) -> None:
        self.last_status = message
        self._refresh_status_label()

    def _update_target_video_metrics(self) -> None:
        try:
            self._target_width, self._target_height = map(int, self.resolution_combo.currentText().split("x"))
        except Exception:
            self._target_width, self._target_height = None, None
        try:
            self._target_fps = int(self.fps_combo.currentText())
        except Exception:
            self._target_fps = None
        self._refresh_status_label()

    def _reset_live_video_metrics(self) -> None:
        self._live_width = None
        self._live_height = None
        self._live_fps = None
        self._fps_last_tick = perf_counter()
        self._fps_frame_count = 0
        self._refresh_status_label()

    def _update_action_states(self) -> None:
        is_live_active = self.timer.isActive() and self.capture_service is not None
        is_playback_active = self.playback_timer.isActive() and self.playback_service.cap is not None
        has_playback = self.playback_service.cap is not None

        self.start_btn.setEnabled(not is_live_active)
        self.stop_btn.setEnabled(is_live_active)
        self.detect_btn.setEnabled(is_live_active)
        self.rec_start_btn.setEnabled(is_live_active and not self.recorder.is_recording)
        self.rec_stop_btn.setEnabled(is_live_active and self.recorder.is_recording)

        self.open_video_btn.setEnabled(not is_live_active)
        self.stop_playback_icon_btn.setEnabled(has_playback)
        self.playback_seek_slider.setEnabled(has_playback)
        self.back_btn.setEnabled(has_playback)
        self.play_pause_btn.setEnabled(has_playback)
        self.forward_btn.setEnabled(has_playback)
        self.playback_detect_btn.setEnabled(has_playback)
        self.big_play_btn.setEnabled(has_playback)
        self.export_detected_btn.setEnabled(True)
        self.playback_fullscreen_btn.setEnabled(self._last_playback_pixmap is not None)
        self.live_fullscreen_btn.setEnabled(self._last_live_pixmap is not None)

        _ = is_playback_active

    def _preload_models_on_startup(self) -> None:
        self._set_status("正在预加载算法模型，请稍候...")
        QApplication.processEvents()

        preload_results = self.detector.preload_yolo_models(self.config.yolo_model_candidates)
        success_count = sum(1 for ok in preload_results.values() if ok)
        total_count = len(self.config.yolo_model_candidates)

        self.apply_model_selection(show_message_box=False)

        if total_count == 0:
            self._set_status("未配置YOLO候选模型，系统就绪")
        elif success_count == total_count:
            self._set_status(f"模型预加载完成：{success_count}/{total_count} 成功")
        elif success_count > 0:
            self._set_status(f"模型预加载部分成功：{success_count}/{total_count}，失败模型将自动降级")
        else:
            self._set_status("YOLO模型预加载失败，将使用传统算法，系统可继续运行")

    def _can_read_camera(self, index: int) -> bool:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return False
        ok, frame = cap.read()
        cap.release()
        return ok and frame is not None and getattr(frame, "size", 0) > 0

    def _load_camera_list(self) -> None:
        current_data = self.camera_combo.currentData()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        available = []
        for i in range(5):
            if self._can_read_camera(i):
                available.append(i)
        if not available:
            self.camera_combo.addItem("无可用摄像头", -1)
        else:
            for idx in available:
                self.camera_combo.addItem(f"Camera {idx}", idx)
            if current_data in available:
                self.camera_combo.setCurrentIndex(available.index(current_data))
        self.camera_combo.blockSignals(False)

    def _frame_to_pixmap(self, frame) -> QPixmap:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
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
        # Hybrid 模式已下线，仅 yolo 模式需要启用 YOLO 版本下拉框。
        # self.yolo_model_combo.setEnabled(self.model_mode_combo.currentText().strip() in {"hybrid", "yolo"})
        self.yolo_model_combo.setEnabled(self.model_mode_combo.currentText().strip() in {"yolo"})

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

    def _schedule_playback_controls_hide(self) -> None:
        if self.playback_service.cap is None or self.playback_service.paused:
            return
        self.playback_hover_hide_timer.start()

    def _hide_playback_controls_if_playing(self) -> None:
        if self.playback_service.cap is not None and not self.playback_service.paused:
            self._set_playback_controls_visible(False)

    def eventFilter(self, obj, event) -> bool:
        hover_widgets = {
            self.playback_label,
            self.playback_overlay,
            self.playback_seek_slider,
            self.back_btn,
            self.play_pause_btn,
            self.forward_btn,
            self.playback_detect_btn,
            self.open_video_btn,
            self.export_detected_btn,
            self.stop_playback_icon_btn,
        }
        if obj in hover_widgets:
            if event.type() in {QEvent.Enter, QEvent.MouseMove}:
                self.playback_hover_hide_timer.stop()
                self._set_playback_controls_visible(True)
                return False
            if event.type() == QEvent.Leave:
                self._schedule_playback_controls_hide()
                return False
        return super().eventFilter(obj, event)

    def nativeEvent(self, eventType, message):
        if sys.platform.startswith("win") and eventType == "windows_generic_MSG":
            msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
            if msg.message == self.WM_DEVICECHANGE and msg.wParam in {
                self.DBT_DEVICEARRIVAL,
                self.DBT_DEVICEREMOVECOMPLETE,
            }:
                if not self._camera_refresh_timer.isActive():
                    self._camera_refresh_timer.start()
        return super().nativeEvent(eventType, message)

    def show_live_fullscreen(self) -> None:
        if self._last_live_pixmap is None:
            QMessageBox.information(self, "提示", "当前无实时画面可全屏显示")
            return
        self.live_fullscreen_viewer.showFullScreen()
        self.live_fullscreen_viewer.set_pixmap(self._last_live_pixmap)

    def show_playback_fullscreen(self) -> None:
        if self._last_playback_pixmap is None:
            QMessageBox.information(self, "提示", "当前无回放画面可全屏显示")
            return
        self.playback_fullscreen_viewer.showFullScreen()
        self.playback_fullscreen_viewer.set_pixmap(self._last_playback_pixmap)

    def start_camera(self) -> None:
        if self.playback_timer.isActive() or self.playback_service.cap is not None:
            self.stop_playback()

        idx = self.camera_combo.currentData()
        if idx is None or idx < 0:
            QMessageBox.warning(self, "提示", "未检测到可用摄像头")
            return

        width, height = map(int, self.resolution_combo.currentText().split("x"))
        fps = int(self.fps_combo.currentText())

        self.capture_service = VideoCaptureService(camera_index=idx, settings=CaptureSettings(width, height, fps))
        try:
            self.capture_service.open()
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))
            self.capture_service = None
            return

        self._update_target_video_metrics()
        self._reset_live_video_metrics()
        self.timer.start(33)
        self._set_status(f"摄像头已启动: {idx}")
        self._update_action_states()

    def stop_camera(self) -> None:
        self.timer.stop()
        if self.capture_service:
            self.capture_service.release()
            self.capture_service = None
        self.recorder.stop()
        self._last_live_pixmap = None
        self.live_label.clear()
        self.live_label.setText("实时画面")
        self._reset_live_video_metrics()
        self._set_status("摄像头已停止")
        self._update_action_states()

    # 摄像头运行中切换下拉项时自动重连到新设备。
    def on_camera_selection_changed(self) -> None:
        if not (self.timer.isActive() and self.capture_service is not None):
            return

        was_recording = self.recorder.is_recording
        self.stop_camera()
        self.start_camera()
        # 自动重新开始录像，不让录像中途断掉
        if was_recording and self.capture_service is not None:
            self.start_recording()

    def toggle_detection(self) -> None:
        if not (self.timer.isActive() and self.capture_service is not None):
            self._set_status("请先启动摄像头后再切换检测")
            return
        self.detect_enabled = not self.detect_enabled
        self.detect_btn.setText("关闭检测" if self.detect_enabled else "开启检测")
        self._set_status("已开启智能检测" if self.detect_enabled else "已关闭智能检测")

    def start_recording(self) -> None:
        if not (self.timer.isActive() and self.capture_service is not None):
            self._set_status("请先启动摄像头后再开始录制")
            return

        self.recorder.prefix = self.record_prefix_input.text().strip() or "video"
        self.recorder.interval_minutes = self.interval_spin.value()
        self.recorder.format = self.format_combo.currentText()
        self.recorder.start()
        self._set_status(
            f"开始录制，分段={self.recorder.interval_minutes}分钟，格式={self.recorder.format}"
        )
        self._update_action_states()

    def stop_recording(self) -> None:
        self.recorder.stop()
        self._set_status("录制已停止")
        self._update_action_states()

    def update_frame(self) -> None:
        if not self.capture_service:
            return
        ok, frame = self.capture_service.read()
        if not ok:
            self._set_status("读取摄像头画面失败")
            return

        self._live_height, self._live_width = frame.shape[:2]
        self._fps_frame_count += 1
        now_tick = perf_counter()
        elapsed = now_tick - self._fps_last_tick
        if elapsed >= 0.5:
            self._live_fps = self._fps_frame_count / elapsed
            self._fps_last_tick = now_tick
            self._fps_frame_count = 0

        if self.detect_enabled:
            frame = self.detector.draw_detections(frame, self.detector.detect(frame))

        now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, now_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        output_width, output_height = map(int, self.resolution_combo.currentText().split("x"))
        output_fps = int(self.fps_combo.currentText())
        new_file = self.recorder.write(frame, output_size=(output_width, output_height), output_fps=output_fps)
        if new_file is not None:
            self._set_status(f"新录制文件: {new_file}")
        else:
            self._refresh_status_label()

        self._last_live_pixmap = self._frame_to_pixmap(frame)
        self.live_label.setPixmap(self._scale_for_label(self._last_live_pixmap, self.live_label))
        if self.live_fullscreen_viewer.isVisible():
            self.live_fullscreen_viewer.set_pixmap(self._last_live_pixmap)
        self._update_action_states()

    def open_video(self) -> None:
        if self.timer.isActive() or self.capture_service is not None:
            self.stop_camera()

        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", str(self.config.output_dir), "Video Files (*.mp4 *.avi *.mkv *.mov)")
        if not file_path:
            return
        try:
            self.playback_service.open(Path(file_path))
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))
            return

        duration_seconds = self.playback_service.get_duration_seconds()
        self.playback_seek_slider.setRange(0, max(0, duration_seconds))
        self.playback_seek_slider.setValue(0)
        self.playback_progress_label.setText(f"{self._format_seconds(0)} / {self._format_seconds(duration_seconds)}")
        self.stop_playback_icon_btn.setVisible(True)
        self.playback_hover_hide_timer.stop()
        self._set_playback_controls_visible(True)
        self._update_playback_visual_state()

        self.playback_timer.start(33)
        self._schedule_playback_controls_hide()
        self._set_status(f"开始回放: {file_path}")
        self._update_action_states()

    def pause_video(self) -> None:
        if self.playback_service.cap is None:
            self._set_status("请先打开视频")
            return
        paused = self.playback_service.toggle_pause()
        self.playback_hover_hide_timer.stop()
        self._set_playback_controls_visible(True)
        if not paused:
            self._schedule_playback_controls_hide()
        self._update_playback_visual_state()
        self._set_status("回放已暂停" if paused else "回放继续")

    def stop_playback(self) -> None:
        self.playback_timer.stop()
        self.playback_service.release()
        self._last_playback_pixmap = None
        self.playback_label.clear()
        self.playback_label.setText("回放画面")
        self.playback_seek_slider.setRange(0, 0)
        self.playback_seek_slider.setValue(0)
        self.playback_progress_label.setText("00:00 / 00:00")
        self.stop_playback_icon_btn.setVisible(False)
        self.playback_detect_btn.setChecked(False)
        self.playback_hover_hide_timer.stop()
        self._set_playback_controls_visible(False)
        self._update_playback_visual_state()
        self._user_is_dragging_slider = False
        self._set_status("回放已停止")
        self._update_action_states()

    def update_playback_frame(self) -> None:
        ok, frame = self.playback_service.read_frame()
        if not ok:
            return

        if self.playback_detect_enabled:
            frame = self.detector.draw_detections(frame, self.detector.detect(frame))

        current_seconds = self.playback_service.get_current_seconds()
        duration_seconds = self.playback_service.get_duration_seconds()
        if not self._user_is_dragging_slider:
            self.playback_seek_slider.blockSignals(True)
            self.playback_seek_slider.setValue(max(0, min(current_seconds, duration_seconds)))
            self.playback_seek_slider.blockSignals(False)
        self.playback_progress_label.setText(
            f"{self._format_seconds(current_seconds)} / {self._format_seconds(duration_seconds)}"
        )

        self._last_playback_pixmap = self._frame_to_pixmap(frame)
        self.playback_label.setPixmap(self._scale_for_label(self._last_playback_pixmap, self.playback_label))
        if self.playback_fullscreen_viewer.isVisible():
            self.playback_fullscreen_viewer.set_pixmap(self._last_playback_pixmap)
        self._update_action_states()

    def seek_playback_relative(self, delta_seconds: int) -> None:
        if self.playback_service.cap is None:
            self._set_status("请先打开视频")
            return
        self.playback_service.seek_relative_seconds(delta_seconds)
        current_seconds = self.playback_service.get_current_seconds()
        duration_seconds = self.playback_service.get_duration_seconds()
        self.playback_seek_slider.blockSignals(True)
        self.playback_seek_slider.setValue(max(0, min(current_seconds, duration_seconds)))
        self.playback_seek_slider.blockSignals(False)
        self._set_status(f"已跳转 {delta_seconds:+d} 秒")

    def on_seek_slider_pressed(self) -> None:
        self._user_is_dragging_slider = True

    def seek_playback_from_slider(self) -> None:
        self._user_is_dragging_slider = False
        if self.playback_service.cap is None:
            self._set_status("请先打开视频")
            return
        target = self.playback_seek_slider.value()
        self.playback_service.seek_seconds(target)
        self._set_status(f"已跳转到 {target} 秒")

    def toggle_playback_detection(self, enabled: bool) -> None:
        self.playback_detect_enabled = enabled
        self._set_status("回放检测已开启" if enabled else "回放检测已关闭")

    def export_detected_video(self) -> None:
        if self.playback_service.cap is not None and self.playback_service.current_file_path is not None:
            input_path = str(self.playback_service.current_file_path)
        else:
            input_path, _ = QFileDialog.getOpenFileName(
                self,
                "选择待检测导出视频",
                str(self.config.output_dir),
                "Video Files (*.mp4 *.avi *.mkv *.mov)",
            )
            if not input_path:
                return

        default_name = Path(input_path).stem + "_detected.mp4"
        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存检测结果视频",
            str(self.config.output_dir / default_name),
            "MP4 Files (*.mp4);;AVI Files (*.avi)",
        )
        if not output_path:
            return

        try:
            target_width, target_height = map(int, self.resolution_combo.currentText().split("x"))
        except Exception:
            target_width, target_height = 1280, 720

        try:
            target_fps = float(int(self.fps_combo.currentText()))
        except Exception:
            target_fps = 25.0

        mode = self.model_mode_combo.currentText().strip()
        yolo_name = self.yolo_model_combo.currentText().strip()
        ok_model, model_msg = self.detector.set_mode(mode, yolo_model_name=yolo_name)
        if not ok_model:
            QMessageBox.warning(self, "模型提示", f"当前模型应用失败，已按可用模式导出。\n{model_msg}")
        self._set_status(f"导出使用模型: {self.detector.mode}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            QMessageBox.critical(self, "错误", f"无法打开视频文件: {input_path}")
            return

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ext = Path(output_path).suffix.lower()
        if ext == ".avi":
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(output_path, fourcc, target_fps, (target_width, target_height))
        if not writer.isOpened():
            cap.release()
            QMessageBox.critical(self, "错误", f"无法创建输出文件: {output_path}")
            return

        progress = QProgressDialog("正在导出检测结果...", "取消", 0, max(frame_count, 1), self)
        progress.setWindowTitle("离线检测导出")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)

        processed = 0
        cancelled = False
        self._set_status(
            f"开始离线检测导出: {target_width}x{target_height} @ {target_fps:.1f}FPS, 模式={self.detector.mode}"
        )

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detected_frame = self.detector.draw_detections(frame, self.detector.detect(frame))
            detected_frame = cv2.resize(detected_frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
            writer.write(detected_frame)

            processed += 1
            progress.setValue(min(processed, max(frame_count, 1)))
            QApplication.processEvents()
            if progress.wasCanceled():
                cancelled = True
                break

        progress.close()
        cap.release()
        writer.release()

        if cancelled:
            self._set_status("检测结果导出已取消")
            QMessageBox.information(self, "提示", "检测结果导出已取消")
            return

        self._set_status(f"检测结果导出成功: {output_path}")
        QMessageBox.information(
            self,
            "完成",
            (
                f"检测结果导出成功:\n{output_path}\n\n"
                f"导出参数: {target_width}x{target_height}, {target_fps:.1f}FPS, 模型={self.detector.mode}"
            ),
        )

    def convert_video(self) -> None:
        input_path, _ = QFileDialog.getOpenFileName(self, "选择待转换文件", str(self.config.output_dir), "Video Files (*.mp4 *.avi *.mkv *.mov)")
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
        self.live_fullscreen_viewer.close()
        self.playback_fullscreen_viewer.close()
        super().closeEvent(event)


def run() -> None:
    app = QApplication(sys.argv)
    window = VideoSystemWindow()
    window.show()
    sys.exit(app.exec_())
