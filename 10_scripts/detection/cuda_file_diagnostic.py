#!/usr/bin/env python3
"""Minimal CUDA visibility diagnostic for script-file execution."""

import os

import torch


print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch", torch.__version__, torch.version.cuda)
print("available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
