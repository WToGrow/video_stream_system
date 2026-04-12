MAIN_WINDOW_QSS = """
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

QMessageBox {
    background-color: #f3f6fb;
}
QMessageBox QLabel {
    color: #111111;
    font-size: 13px;
    font-weight: 600;
}
QMessageBox QPushButton {
    color: #111111;
    background-color: #e6ecf7;
    border: 1px solid #9aa9c0;
    border-radius: 6px;
    padding: 6px 12px;
    min-width: 72px;
}
QMessageBox QPushButton:hover {
    background-color: #d8e2f3;
}
"""
