"""Shared Modal setup for the YOLO experiments (image, cache volume)."""
import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.3.240", "torch==2.5.1", "torchvision==0.20.1")
)
# Datasets, pretrained weights and results are kept between runs.
volume = modal.Volume.from_name("splitai-yolo", create_if_missing=True)
VOL = "/vol"
