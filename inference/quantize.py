from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

from utils.gpu_utils import log_gpu_memory
from utils.logging_utils import get_logger

logger = get_logger(__name__)

QuantMethod = Literal["gptq", "awq"]


def merge_lora_adapter(
    base_model_name: str,
    adapter_path: Path,
    output_path: Path,
) -> Path:
    logger.info(f"loading base model: {base_model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    logger.info(f"loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))

    logger.info("merging lora weights into base")
    model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    log_gpu_memory(label="after merge")
    logger.info(f"merged model saved to {output_path}")
    return output_path


def quantize_gptq(
    merged_model_path: Path,
    output_path: Path,
    calibration_dataset: list[str],
    bits: int = 4,
    group_size: int = 128,
) -> Path:
    logger.info(f"GPTQ {bits}-bit quantization (group_size={group_size})")

    gptq_config = GPTQConfig(
        bits=bits,
        dataset=calibration_dataset,
        group_size=group_size,
        desc_act=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(merged_model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(merged_model_path),
        quantization_config=gptq_config,
        device_map="auto",
    )

    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    log_gpu_memory(label="after GPTQ")
    logger.info(f"GPTQ model saved to {output_path}")
    return output_path


def quantize_awq(
    merged_model_path: Path,
    output_path: Path,
    bits: int = 4,
    group_size: int = 128,
    zero_point: bool = True,
) -> Path:
    try:
        from awq import AutoAWQForCausalLM
    except ImportError:
        raise RuntimeError(
            "autoawq not installed — run: pip install autoawq "
            "or use quantize_gptq() which uses transformers natively"
        )

    logger.info(f"AWQ {bits}-bit quantization (group_size={group_size})")

    quant_config = {
        "zero_point": zero_point,
        "q_group_size": group_size,
        "w_bit": bits,
        "version": "GEMM",
    }

    tokenizer = AutoTokenizer.from_pretrained(str(merged_model_path))
    model = AutoAWQForCausalLM.from_pretrained(
        str(merged_model_path),
        low_cpu_mem_usage=True,
        use_cache=False,
    )
    model.quantize(tokenizer, quant_config=quant_config)

    output_path.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    logger.info(f"AWQ model saved to {output_path}")
    return output_path


def run_quantization_pipeline(
    base_model_name: str,
    adapter_path: Path,
    output_base: Path,
    method: QuantMethod = "awq",
    calibration_texts: list[str] | None = None,
) -> dict[str, Path]:
    merged_path = output_base / "merged"
    quantized_path = output_base / f"quantized_{method}"

    merged_model_path = merge_lora_adapter(base_model_name, adapter_path, merged_path)

    if method == "gptq":
        calib = calibration_texts or _default_calibration_texts()
        quant_path = quantize_gptq(merged_model_path, quantized_path, calib)
    else:
        quant_path = quantize_awq(merged_model_path, quantized_path)

    return {"merged": merged_model_path, "quantized": quant_path}


def _default_calibration_texts() -> list[str]:
    return [
        "The contract specifies the terms of the agreement between the parties.",
        "Financial statements must be prepared in accordance with GAAP standards.",
        "The plaintiff filed a motion for summary judgment in the district court.",
        "Revenue recognition is governed by ASC 606 for most commercial contracts.",
        "The merger agreement requires shareholder approval under Delaware corporate law.",
        "The borrower shall maintain a minimum interest coverage ratio of 2.5x.",
        "Indemnification obligations survive termination of this agreement for three years.",
        "The covenant requires quarterly compliance certificates delivered to the agent.",
    ] * 32
