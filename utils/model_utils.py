from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def load_model_for_inference(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
    quantization: Optional[str] = None,
) -> tuple[AutoModelForCausalLM, PreTrainedTokenizer]:
    logger.info(f"loading model for inference: {model_path}")

    if quantization == "awq":
        try:
            from awq import AutoAWQForCausalLM

            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoAWQForCausalLM.from_quantized(
                model_path,
                fuse_layers=True,
                trust_remote_code=False,
            )
            logger.info("AWQ model loaded with fused layers")
            return model, tokenizer
        except ImportError:
            logger.warning(
                "autoawq not installed — falling back to AutoModelForCausalLM"
            )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device_map,
        torch_dtype=dtype,
        trust_remote_code=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"loaded | params={param_count / 1e9:.2f}B | dtype={dtype}")
    return model, tokenizer


def count_trainable_params(model: AutoModelForCausalLM) -> dict[str, int | float]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable": trainable,
        "total": total,
        "trainable_pct": round(100 * trainable / total, 3),
    }


def save_checkpoint(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizer,
    output_path: Path,
    safe_serialization: bool = True,
) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path), safe_serialization=safe_serialization)
    tokenizer.save_pretrained(str(output_path))
    logger.info(f"checkpoint saved to {output_path}")
