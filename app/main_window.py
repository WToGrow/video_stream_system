from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from PyQt5.QtCore import QEvent, QTimer, Qt
from PyQt5.QtGui import QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QShortcut,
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
from .video_capture import CaptureSettings, VideoCaptureService


class FullscreenViewer(QWidget):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.Window)
        self.setStyleSheet("background-color: #000;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.video_label = QLabel("等待画面...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("color: #cbd5e1; background-color: #000;")
        layout.addWidget(self.video_label)

        self._pixmap: Optional[QPixmap] = None
        self.esc_shortcut = QShortcut(QKeySequence("Esc"), self)
        self.esc_shortcut.activated.connect(self.close)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled)


class CollapsibleSection(QWidget):
    def __init__(self, title: str, content_widget: QWidget, expanded: bool = True) -> None:
        super().__init__()
        self.setObjectName("controlSection")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.header_frame = QFrame()
        self.header_frame.setObjectName("sectionHeader")
        header_layout = QHBoxLayout(self.header_frame)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(8)

        self.leading_line = QFrame()
        self.leading_line.setObjectName("sectionHeaderLine")
        self.leading_line.setFrameShape(QFrame.HLine)
        self.leading_line.setFixedHeight(2)

        self.toggle_btn = QToolButton()
        self.toggle_btn.setObjectName("sectionToggle")
        self.toggle_btn.setText(title)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)

        self.trailing_line = QFrame()
        self.trailing_line.setObjectName("sectionHeaderLine")
        self.trailing_line.setFrameShape(QFrame.HLine)
        self.trailing_line.setFixedHeight(2)

        header_layout.addWidget(self.leading_line, 1)
        header_layout.addWidget(self.toggle_btn, 0)
        header_layout.addWidget(self.trailing_line, 1)

        self.content_widget = content_widget
        self.content_widget.setVisible(expanded)

        self.toggle_btn.toggled.connect(self._on_toggled)

        layout.addWidget(self.header_frame)
        layout.addWidget(self.content_widget)

    def _on_toggled(self, checked: bool) -> None:
        self.toggle_btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.content_widget.setVisible(checked)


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
        self.playback_detect_enabled = False
        self._user_is_dragging_slider = False
        self._playback_controls_visible = True

        self.playback_hover_hide_timer = QTimer(self)
        self.playback_hover_hide_timer.setSingleShot(True)
        self.playback_hover_hide_timer.setInterval(1200)
        self.playback_hover_hide_timer.timeout.connect(self._hide_playback_controls_if_playing)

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

        self.status_label = QLabel(self.last_status)
        self.status_label.setObjectName("statusLabel")
        root_layout.addWidget(self.status_label)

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
        self.model_mode_combo.addItems(["hybrid", "classic_all", "haar_face", "hog_person", "yolo"])
        self.model_mode_combo.setCurrentText(self.config.default_model_mode)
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
        self.detect_btn.clicked.connect(self.toggle_detection)
        self.apply_model_btn.clicked.connect(self.apply_model_selection)
        self.model_mode_combo.currentTextChanged.connect(self._update_model_widgets_state)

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
        self.setStyleSheet(
            """
            * { font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC"; color: #e6edf7; }
            QMainWindow { background-color: #0a0f1a; }
            QLabel#titleLabel { color: #f8fbff; font-size: 22px; font-weight: 700; }
            QLabel#videoPanel { background-color: #0e1628; color: #8ea0b9; border: 1px solid #23324a; border-radius: 12px; padding: 8px; }
            QLabel#videoPanel:hover { border: 1px solid #3d5f8d; }

            QWidget#controlSection { margin-top: 2px; }
            QFrame#sectionHeader {
                background: transparent;
                border: none;
            }
            QFrame#sectionHeaderLine {
                background: transparent;
                border: none;
                border-top: 2px solid #2b4368;
                min-height: 2px;
                max-height: 2px;
            }
            QToolButton#sectionToggle {
                background: transparent;
                border: none;
                padding: 4px 10px;
                font-size: 18px;
                font-weight: 800;
                color: #eaf2ff;
            }
            QToolButton#sectionToggle:hover { color: #eef4ff; }

            QGroupBox#controlCard {
                border: 1px solid #273a56;
                border-radius: 10px;
                margin-top: 16px;
                padding-top: 10px;
                background-color: #0f192b;
            }
            QGroupBox#controlCard::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 2px 8px;
                color: #d6e5ff;
                font-size: 13px;
                font-weight: 700;
                background-color: #14243b;
                border: 1px solid #2c4363;
                border-radius: 6px;
            }

            QLabel { color: #d9e4f3; font-size: 12px; font-weight: 600; }
            QLabel#formLabel { font-size: 15px; font-weight: 700; color: #e7f0ff; }
            QPushButton {
                background-color: #2a5fd8; color: #f1f6ff; border: 1px solid #3b6fdf;
                border-radius: 8px; padding: 7px 10px; font-weight: 600; min-height: 30px;
            }
            QPushButton:hover { background-color: #3a70e8; border-color: #4c81ee; }
            QPushButton:pressed { background-color: #1f4fb9; border-color: #2f60c6; }
            QPushButton#cornerFullscreenBtn { min-height: 0px; background-color: rgba(10, 18, 32, 220); border: 1px solid #4b607f; border-radius: 6px; padding: 0; }
            QWidget#playbackOverlay {
                background: transparent;
                border: none;
            }
            QLabel#playbackProgressLabel {
                color: #f8fbff;
                font-size: 12px;
                font-weight: 700;
                background-color: rgba(10, 16, 28, 185);
                border: 1px solid rgba(140, 170, 210, 170);
                border-radius: 6px;
                padding: 2px 8px;
            }
            QSlider#playbackSeekSlider {
                background: transparent;
            }
            QSlider#playbackSeekSlider::groove:horizontal {
                height: 6px;
                border-radius: 3px;
                background: rgba(235, 242, 255, 165);
            }
            QSlider#playbackSeekSlider::sub-page:horizontal {
                background: #5a9dff;
                border-radius: 3px;
            }
            QSlider#playbackSeekSlider::add-page:horizontal {
                background: rgba(255, 255, 255, 110);
                border-radius: 3px;
            }
            QSlider#playbackSeekSlider::handle:horizontal {
                background: #ffffff;
                border: 1px solid #3f6fad;
                width: 14px;
                margin: -6px 0;
                border-radius: 7px;
            }
            QToolButton#playbackIconBtn {
                background-color: rgba(255, 255, 255, 25);
                border: 1px solid rgba(255, 255, 255, 210);
                border-radius: 16px;
                min-width: 32px;
                min-height: 32px;
                max-width: 32px;
                max-height: 32px;
                padding: 0;
                color: #ffffff;
            }
            QToolButton#playbackIconBtn:hover { background-color: rgba(255, 255, 255, 60); border-color: #ffffff; }
            QToolButton#playbackAuxBtn {
                background: transparent;
                border: 1px solid rgba(255, 255, 255, 180);
                border-radius: 14px;
                min-width: 28px;
                min-height: 28px;
                max-width: 28px;
                max-height: 28px;
                padding: 0;
                color: #ffffff;
                font-size: 12px;
                font-weight: 700;
            }
            QToolButton#playbackAuxBtn:hover {
                background-color: rgba(255, 255, 255, 35);
                border-color: #ffffff;
            }
            QToolTip {
                background-color: #000000;
                color: #ffffff;
                border: 1px solid #2a2a2a;
                padding: 4px 6px;
            }
            QToolButton#playbackCloseBtn {
                background: transparent;
                border: none;
                color: #ffffff;
                font-size: 18px;
                font-weight: 700;
                min-width: 24px;
                min-height: 24px;
                max-width: 24px;
                max-height: 24px;
                padding: 0;
            }
            QToolButton#playbackCloseBtn:hover {
                background-color: rgba(255, 255, 255, 45);
                border-radius: 12px;
            }
            QToolButton#playbackBigPlayBtn {
                background-color: rgba(6, 10, 18, 185);
                border: 2px solid rgba(230, 242, 255, 220);
                border-radius: 28px;
                min-width: 56px;
                min-height: 56px;
                max-width: 56px;
                max-height: 56px;
                padding: 0;
            }
            QToolButton#playbackBigPlayBtn:hover {
                background-color: rgba(28, 44, 72, 225);
                border-color: #ffffff;
            }

            QComboBox, QSpinBox, QLineEdit {
                background-color: #d8dee9; color: #1c2431; border: 1px solid #5e6f87;
                border-radius: 7px; padding: 6px 8px; min-height: 26px; selection-background-color: #7ca8ff;
            }
            QComboBox QAbstractItemView {
                background-color: #e8edf6;
                color: #1a2230;
                selection-background-color: #8ab2ff;
                selection-color: #111827;
                border: 1px solid #6b7f9c;
            }
            QLabel#statusLabel { color: #9ec3ff; font-size: 12px; background-color: #0d1525; border: 1px solid #24354d; border-radius: 8px; padding: 7px 10px; }
            """
        )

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

    def _set_status(self, message: str) -> None:
        self.last_status = message
        self.status_label.setText(message)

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
        self.yolo_model_combo.setEnabled(self.model_mode_combo.currentText().strip() in {"hybrid", "yolo"})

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

        self.timer.start(max(10, int(1000 / max(fps, 1))))
        self._set_status(f"摄像头已启动: {idx}, {width}x{height}@{fps}FPS")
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
        self._set_status("摄像头已停止")
        self._update_action_states()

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

        if self.detect_enabled:
            frame = self.detector.draw_detections(frame, self.detector.detect(frame))

        now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, now_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        new_file = self.recorder.write(frame, int(self.fps_combo.currentText()))
        if new_file is not None:
            self._set_status(f"新录制文件: {new_file}")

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

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            QMessageBox.critical(self, "错误", f"无法打开视频文件: {input_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ext = Path(output_path).suffix.lower()
        if ext == ".avi":
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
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
        self._set_status("开始离线检测导出，请稍候...")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detected_frame = self.detector.draw_detections(frame, self.detector.detect(frame))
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
        QMessageBox.information(self, "完成", f"检测结果导出成功:\n{output_path}")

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
