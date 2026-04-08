# Python 视频流采集与处理系统

基于 Python + OpenCV + PyQt5 + YOLOv8 的完整实训项目，支持摄像头采集、实时显示、定时分段存储、分辨率/FPS 调整、视频回放、格式转换，以及基础目标检测（人脸/行人/车辆）。

## 1. 功能清单

- 摄像头视频流获取（支持多摄像头枚举与选择）
- 实时视频流展示（GUI 双窗口：实时 + 回放）
- 定时存储视频流（可设定间隔，支持手动开始/停止）
- 视频格式处理
  - 分辨率切换（1080p/720p/480p）
  - FPS 调整（30/25/15）
  - 文件格式转换（FFmpeg）
- 本地视频回放（打开、暂停/继续、停止）
- 视频智能分析
  - 人脸检测（Haar Cascade）
  - 行人检测（HOG + SVM）
  - 车辆/行人检测（YOLOv8，自动降级容错）

## 2. 项目结构

```text
python_video_stream_system/
├─ app/
│  ├─ __init__.py
│  ├─ config.py           # 系统配置
│  ├─ video_capture.py    # 摄像头采集服务
│  ├─ recording.py        # 定时分段录制
│  ├─ playback.py         # 本地回放
│  ├─ converter.py        # 视频格式转换
│  ├─ detector.py         # 人脸/行人/车辆检测
│  └─ main_window.py      # PyQt5 主界面
├─ main.py                # 程序入口
├─ requirements.txt       # Python 依赖
└─ README.md
```

## 3. 环境准备（Windows）

1. 安装 Python 3.10+。
2. 安装 FFmpeg 并将其加入系统 PATH。

### 3.1 CPU 方案（通用）

```bash
pip install -r requirements.txt
```

### 3.2 CUDA 方案（推荐，YOLO 更流畅）

> 已验证设备示例：NVIDIA 驱动 CUDA 12.6，可直接使用 `cu124` 轮子（向下兼容）。

```bash
pip install -r requirements.cuda.txt
```

若你希望手动执行（等价命令）：

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch torchvision torchaudio
pip install opencv-python>=4.9.0 PyQt5>=5.15.10 numpy>=1.26.0 ultralytics>=8.2.0 ffmpeg-python>=0.2.0
```

安装完成后可验证：

```bash
python -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 4. 启动方式

```bash
python main.py
```

## 5. 使用说明

1. 在“采集与参数”区域选择摄像头、分辨率和 FPS，点击“启动摄像头”。
2. 点击“关闭检测/开启检测”可切换实时检测。
3. 在“录制与转换”区域配置录制格式和分段间隔，点击“开始录制”。
4. 点击“停止录制”可结束写盘。
5. 点击“格式转换”选择输入和输出文件进行转码。
6. 在“视频回放”区域点击“打开视频”，可进行暂停/继续和停止。

## 6. 检测能力说明

- 人脸检测：OpenCV Haar Cascade（无需额外模型）
- 行人检测：OpenCV HOG + SVM（CPU可运行）
- YOLOv8：用于补充车辆/行人检测，若模型加载失败会自动降级，不影响程序启动

## 7. 可扩展建议

- 新增 RTSP/RTMP 推流模块
- 新增目标跟踪（KCF / DeepSORT）
- 增加云端存储上传（对象存储/自建服务器）
- 引入线程池与异步队列进一步优化性能

## 8. 注意事项

- 首次使用 YOLOv8 可能会下载模型文件，需要联网。
- 如果摄像头无法打开，请确认系统权限和设备占用状态。
- 若格式转换失败，请检查 FFmpeg 是否可用（命令行 `ffmpeg -version`）。
