"""Deterministic seeding and hardware device selection across CPU, CUDA, and Apple MPS."""

from __future__ import annotations

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Enable TF32 TensorCores on Ampere+ GPUs (A100/L4/H100) for faster FP32 ops
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    """Return the best available compute device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_hardware_summary() -> dict:
    """Collect hardware metadata for training logs and comparison tables."""
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "device_name": "cpu",
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    elif info["mps_available"]:
        info["device_name"] = "Apple Silicon MPS"
        info["bf16_supported"] = False
    else:
        info["bf16_supported"] = False
    return info


def resolve_amp_config(cfg_section: dict, device: torch.device) -> tuple[bool, torch.dtype, bool, str]:
    """Resolve AMP settings `(use_amp, amp_dtype, use_grad_scaler, active_precision_label)`.

    - On Ampere+ CUDA GPUs (e.g. A100) with `precision='bf16'`: uses native `torch.bfloat16`
      with NO GradScaler (avoids FP16 underflow/overflow on `xlm-roberta-large` and Model 1).
    - On older CUDA GPUs without BF16 support (e.g. T4/P100): cleanly falls back from `bf16`
      to `fp16` with `GradScaler`.
    - On CPU / Apple MPS: runs in `fp32`.
    """
    requested = str(cfg_section.get("precision", "")).lower().strip()
    if not requested:
        requested = "fp16" if cfg_section.get("fp16", False) else "fp32"

    if device.type != "cuda" or requested == "fp32":
        return False, torch.float32, False, "fp32"

    if requested == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False, "bf16"
        return True, torch.float16, True, "fp16_fallback"

    if requested == "fp16":
        return True, torch.float16, True, "fp16"

    return False, torch.float32, False, "fp32"
