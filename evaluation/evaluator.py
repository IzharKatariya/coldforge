from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from data.dataset_schema import DatasetDomain
from evaluation.metrics import (
    FINANCIAL_KEYWORDS,
    LEGAL_KEYWORDS,
    compute_bertscore,
    compute_domain_f1,
    compute_perplexity,
    compute_rouge,
)
from utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class EvalConfig:
    model_path: str
    model_label: str
    dataset_path: str
    domain: DatasetDomain = DatasetDomain.LEGAL
    max_new_tokens: int = 256
    temperature: float = 0.1
    batch_size: int = 8
    max_samples: int = 200
    run_bertscore: bool = True


@dataclass
class EvalResults:
    model_label: str
    model_path: str
    num_samples: int
    rouge1_f: float
    rouge2_f: float
    rougeL_f: float
    bertscore_f1: Optional[float]
    perplexity: float
    domain_f1: float
    domain_precision: float
    domain_recall: float
    avg_inference_latency_ms: float
    total_eval_time_s: float


def load_eval_dataset(dataset_path: str, max_samples: int) -> list[dict]:
    import datasets

    ds = datasets.load_from_disk(dataset_path)
    val = ds["validation"]
    if len(val) > max_samples:
        val = val.select(range(max_samples))
    return val.to_list()


def decode_tokens(
    tokenizer: AutoTokenizer,
    input_ids: list[int],
    label_ids: list[int],
) -> tuple[str, str]:
    # Masked (-100) positions are the instruction/input prompt; unmasked positions are the target output.
    prompt_tokens = [tok for tok, lbl in zip(input_ids, label_ids) if lbl == -100]
    if not prompt_tokens:
        prompt_tokens = input_ids
    ref_tokens = [t for t in label_ids if t != -100]
    prompt = tokenizer.decode(prompt_tokens, skip_special_tokens=True)
    reference = tokenizer.decode(ref_tokens, skip_special_tokens=True)
    return prompt, reference


def run_inference_batch(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
) -> tuple[list[str], float]:
    device = next(model.parameters()).device
    model.eval()

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    ).to(device)

    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else 1.0,
        do_sample=temperature > 0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, generation_config=gen_config)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    new_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    generated = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    return generated, elapsed_ms / len(prompts)


def _select_eval_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def evaluate_model(cfg: EvalConfig) -> EvalResults:
    logger.info(f"evaluating: {cfg.model_label}")
    t_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only batch generation requires left padding so new tokens append cleanly.
    tokenizer.padding_side = "left"

    dtype = _select_eval_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()

    try:
        eval_data = load_eval_dataset(cfg.dataset_path, cfg.max_samples)
        prompts, references = [], []
        for sample in eval_data:
            prompt, reference = decode_tokens(
                tokenizer, sample["input_ids"], sample["labels"]
            )
            prompts.append(prompt)
            references.append(reference)

        all_preds: list[str] = []
        all_latencies: list[float] = []

        for i in range(0, len(prompts), cfg.batch_size):
            batch = prompts[i : i + cfg.batch_size]
            preds, avg_lat = run_inference_batch(
                model, tokenizer, batch, cfg.max_new_tokens, cfg.temperature
            )
            all_preds.extend(preds)
            all_latencies.append(avg_lat)
            logger.info(
                f"eval progress: {min(i + cfg.batch_size, len(prompts))}/{len(prompts)}"
            )

        domain_keywords = (
            LEGAL_KEYWORDS if cfg.domain == DatasetDomain.LEGAL else FINANCIAL_KEYWORDS
        )
        rouge = compute_rouge(all_preds, references)
        bertscore_f1: Optional[float] = None
        if cfg.run_bertscore:
            bs = compute_bertscore(all_preds, references)
            bertscore_f1 = bs["bertscore_f1"]

        perplexity = compute_perplexity(references, model, tokenizer)
        domain = compute_domain_f1(all_preds, references, domain_keywords)

        return EvalResults(
            model_label=cfg.model_label,
            model_path=cfg.model_path,
            num_samples=len(prompts),
            rouge1_f=rouge["rouge1_f"],
            rouge2_f=rouge["rouge2_f"],
            rougeL_f=rouge["rougeL_f"],
            bertscore_f1=bertscore_f1,
            perplexity=perplexity,
            domain_f1=domain["domain_f1"],
            domain_precision=domain["domain_precision"],
            domain_recall=domain["domain_recall"],
            avg_inference_latency_ms=sum(all_latencies) / len(all_latencies),
            total_eval_time_s=time.perf_counter() - t_start,
        )
    finally:
        # Release VRAM between sequential model runs in compare_models.py to avoid T4 OOM.
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
