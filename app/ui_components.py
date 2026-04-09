from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QShortcut,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class FullscreenViewer(QWidget):
    """独立的全屏画面显示窗口。"""

    # 执行当前界面组件方法逻辑。
    # 执行对应功能逻辑。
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
    """可折叠区域容器，用于组织控制面板。"""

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
