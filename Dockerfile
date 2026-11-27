FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime
# torch 2.9.1+cu126, torchvision 0.24.1 come with the base image; nothing else is installed.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8
WORKDIR /work
