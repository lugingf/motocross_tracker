FROM python:3.11-slim-bookworm

# CPU wheels also work on Apple Silicon. The GPU Compose override selects CUDA wheels.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/app/data/ultralytics \
    MPLCONFIGDIR=/app/data/matplotlib
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "${TORCH_INDEX_URL}" \
    && python -m pip install -r requirements.txt
COPY mx_tracker ./mx_tracker
COPY configs ./configs
COPY deploy/tracker-entrypoint.sh /usr/local/bin/tracker-entrypoint
RUN chmod +x /usr/local/bin/tracker-entrypoint
ENTRYPOINT ["tracker-entrypoint"]
CMD ["python", "-m", "mx_tracker", "serve", "--config", "configs/tracker.yaml"]
