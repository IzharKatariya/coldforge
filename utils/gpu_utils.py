from __future__ import annotations

import logging
import os
import random

import torch

logger = logging.getLogger(__name__)


def log_gpu_memory(label: str = "") -> None:
    """Call this at key training checkpoints to catch slow memory leaks
    before they OOM at hour 6 of a run."""
    if not torch.cuda.is_available():
        return

    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1e9
        reserved = torch.cuda.memory_reserved(i) / 1e9
        peak = torch.cuda.max_memory_allocated(i) / 1e9
        logger.info(
            f"[{label}] GPU:{i} alloc={allocated:.2f}GB | "
            f"reserved={reserved:.2f}GB | peak={peak:.2f}GB"
        )


def reset_peak_memory_stats() -> None:
    """Reset peak tracking before each training stage so reported peaks
    are per-stage, not cumulative across the whole process."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def get_gpu_memory_summary() -> dict[str, float]:
    """Flat dict suitable for W&B logging or JSON artifact writing."""
    if not torch.cuda.is_available():
        return {"gpu_available": 0.0}

    summary: dict[str, float] = {}
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total = props.total_memory
        p = f"gpu{i}"
        summary[f"{p}_allocated_gb"] = torch.cuda.memory_allocated(i) / 1e9
        summary[f"{p}_reserved_gb"] = torch.cuda.memory_reserved(i) / 1e9
        summary[f"{p}_peak_gb"] = torch.cuda.max_memory_allocated(i) / 1e9
        summary[f"{p}_total_gb"] = total / 1e9
        summary[f"{p}_utilization_pct"] = round(
            100 * torch.cuda.memory_allocated(i) / total, 2
        )
    return summary


def set_seed(seed: int) -> None:
    """Pin all RNG sources. Without fixing numpy and cuda seeds separately
    you get non-reproducible training runs even with the same torch seed."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def assert_bf16_support() -> None:
    """Fail fast if the GPU can't do bfloat16. Better to crash here than get
    a silent dtype fallback that corrupts gradients in confusing ways."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — cannot run QLoRA training")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "GPU does not support bfloat16 — need Ampere (A100/A10G/RTX 30xx) or newer. "
            "Set bf16=false and fp16=true in training config as a fallback."
        )
