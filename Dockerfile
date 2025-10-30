# 使用 NVIDIA CUDA 运行时镜像作为基础镜像（匹配服务器CUDA 12.8）
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

# 更新包列表并安装必要的系统依赖
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    supervisor \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制项目文件
COPY . .

# 安装 Python 依赖
RUN sed -i '/^torch/d' requirements.txt && \
    sed -i '/^pytorch/d' requirements.txt && \
    sed -i '/^torchvision/d' requirements.txt && \
    sed -i '/^torchaudio/d' requirements.txt && \
    pip3 install --no-cache-dir -r requirements.txt && \
    pip3 install --no-cache-dir \
        torch==2.1.2+cu121 \
        torchvision==0.16.2+cu121 \
        torchaudio==2.1.2+cu121 \
        --index-url https://download.pytorch.org/whl/cu121

# 验证安装
RUN python3 -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# 暴露端口
EXPOSE 10095

# 设置默认命令
CMD ["python3", "funasr_wss_server.py"]
