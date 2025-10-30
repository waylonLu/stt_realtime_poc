````shell
# FunASR Real-Time Speech Recognition Demo

基于阿里巴巴FunASR库的实时语音识别演示，使用WebSocket服务器和HTML5网页界面。

## 功能特性

- 实时语音识别，支持流式处理
- 语音活动检测（VAD）
- 自动标点恢复
- 支持麦克风输入和文件上传
- WebSocket API接口

## 快速开始

### 安装虚拟环境并激活：

```bash
python -m venv .venv
source .venv/bin/activate
```

### 1. 安装依赖

```bash
pip install -r requirements.txt
````

### 2. 启动WebSocket服务器

```bash
python funasr_wss_server.py --port 10095
```

### 3. 启动网页界面（可选）

```bash
cd html5
python h5Server.py --host 0.0.0.0 --port 1337
```

在浏览器中打开 `http://localhost:1337`

## 使用方法

1. 在浏览器中打开网页界面
2. 输入WebSocket服务器地址（默认：`ws://localhost:10095`）
3. 选择识别模式（麦克风或文件上传）
4. 点击连接，然后开始录音或上传文件

## 项目结构

- `funasr_wss_server.py` - 完整功能的WebSocket服务器
- `funasr_wss_server_real_time.py` - 简化版实时服务器
- `html5/` - 网页界面
- `requirements.txt` - Python依赖

## 配置选项

- `--port` - WebSocket服务器端口（默认10095）
- `--host` - 服务器主机地址（默认0.0.0.0）
- `--device` - 设备类型（cuda/cpu，默认cuda）
- `--ngpu` - GPU数量（默认1，CPU模式设为0）

## 许可证

MIT License EOF
