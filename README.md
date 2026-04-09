# Python 视频流采集与处理系统

基于 Python + OpenCV + PyQt5 + YOLOv8 的视频流采集与处理实训项目。系统采用“界面层 + 业务服务层”结构，支持摄像头采集、实时显示、定时分段存储、分辨率/FPS 调整、视频回放、格式转换，以及多算法目标检测（人脸/行人/车辆）。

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
  - 车辆/行人检测（YOLOv8）
- 多模式选择
  - classic_all（全传统算法）：Haar cascade + HOG + SVM 组合
  - haar_face（仅人脸）：仅启用 Haar 级联分类器，专门检测正脸。
  - hog_person（仅行人）：仅启用 HOG 特征 + SVM，专门检测全身行人。
  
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
│  ├─ ui_components.py    # 可复用界面组件
│  ├─ styles.py           # 主窗口样式表
│  └─ main_window.py      # PyQt5 主界面
├─ outputs/               # 系统运行时自动构建，保存录制的视频和格式转换文件
├─ video/                 # 存放测试视频
├─ main.py                # 程序入口
├─ requirements.txt       # Python 依赖
└─ README.md
```

## 3. 环境准备（Windows）

### 3.1. 依赖包安装
1. 安装 Python 3.10+。
2. 安装 FFmpeg 并将其加入系统 PATH。

说明：如果使用cpu运行，删除requirement.txt文件中的开始两行即可

```bash
pip install -r requirements.txt
```


### 3.2. 验证gpu（若使用gpu运行模型）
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
2. 点击“关闭检测/开启检测”可切换实时检测（默认启动时开启）。
3. 在“录制与转换”区域配置录制格式和分段间隔，点击“开始录制”。
4. 点击“停止录制”可结束写盘。
5. 点击“格式转换”选择输入和输出文件进行转码。
6. 在“视频回放”区域点击“打开视频”，可进行暂停、继续、停止和视频检测。

## 6. 检测能力说明

- 人脸检测：OpenCV Haar Cascade（
- 行人检测：OpenCV HOG + SVM
- YOLOv8：用于补充车辆/行人检测，若模型加载失败会自动降级，不影响程序启动

## 7. 可扩展建议

- 新增 RTSP/RTMP 推流模块
- 新增目标跟踪（KCF / DeepSORT）
- 增加云端存储上传（对象存储/自建服务器）
- 引入线程池与异步队列进一步优化性能

## 8. 注意事项

- 首次使用 YOLOv8 若本地无模型会自动下载；模型统一存放在项目根目录 `yolo/` 下。
- 如果摄像头无法打开，请确认系统权限和设备占用状态。
- 若格式转换失败，请检查 FFmpeg 是否可用（命令行 `ffmpeg -version`）。
