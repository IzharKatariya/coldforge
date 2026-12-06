from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import torch
from datasets import DatasetDict, load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
)
from trl import SFTTrainer

from training.callbacks import (
    CheckpointCleanupCallback,
    GPUMemoryCallback,
    TrainingMetricsCallback,
)
from training.training_config import TrainingConfig
from utils.gpu_utils import assert_bf16_support, log_gpu_memory, set_seed
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def _select_attn_impl(use_bf16: bool) -> str:
    # FlashAttention-2 requires Ampere+ (sm_80) and flash_attn installed; T4 falls back to SDPA.
    if use_bf16 and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def load_model_and_tokenizer(
    cfg: TrainingConfig,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    if cfg.training.bf16:
        assert_bf16_support()

    compute_dtype = getattr(torch, cfg.bnb.bnb_4bit_compute_dtype)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.bnb.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.bnb.bnb_4bit_use_double_quant,
    )

    attn_impl = _select_attn_impl(cfg.training.bf16)
    logger.info(f"loading {cfg.model_name} | dtype={compute_dtype} | attn={attn_impl}")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=cfg.training.gradient_checkpointing,
    )
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    log_gpu_memory(label="after model load")
    return model, tokenizer


def attach_lora(
    model: AutoModelForCausalLM,
    cfg: TrainingConfig,
) -> AutoModelForCausalLM:
    lora_config = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        target_modules=cfg.lora.target_modules,
        lora_dropout=cfg.lora.lora_dropout,
        bias=cfg.lora.bias,
        task_type=cfg.lora.task_type,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    log_gpu_memory(label="after lora attach")
    return model


def build_training_arguments(cfg: TrainingConfig) -> TrainingArguments:
    # Handle transformers>=4.41 rename from evaluation_strategy to eval_strategy.
    sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"

    kwargs = {
        "output_dir": cfg.training.output_dir,
        "num_train_epochs": cfg.training.num_train_epochs,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "gradient_checkpointing": cfg.training.gradient_checkpointing,
        "learning_rate": cfg.training.learning_rate,
        "weight_decay": cfg.training.weight_decay,
        "lr_scheduler_type": cfg.training.lr_scheduler_type,
        "warmup_ratio": cfg.training.warmup_ratio,
        "max_grad_norm": cfg.training.max_grad_norm,
        "fp16": cfg.training.fp16,
        "bf16": cfg.training.bf16,
        "logging_steps": cfg.training.logging_steps,
        eval_key: "steps",
        "eval_steps": cfg.training.eval_steps,
        "save_strategy": "steps",
        "save_steps": cfg.training.save_steps,
        "save_total_limit": cfg.training.save_total_limit,
        "load_best_model_at_end": cfg.training.load_best_model_at_end,
        "metric_for_best_model": cfg.training.metric_for_best_model,
        "greater_is_better": cfg.training.greater_is_better,
        "report_to": cfg.training.report_to,
        "run_name": cfg.training.run_name,
        "dataloader_num_workers": cfg.training.dataloader_num_workers,
        "optim": "paged_adamw_8bit",
        "seed": cfg.seed,
    }
    return TrainingArguments(**kwargs)


def train(cfg: TrainingConfig) -> Path:
    set_seed(cfg.seed)
    logger.info(f"loading dataset from {cfg.dataset_path}")
    dataset: DatasetDict = load_from_disk(cfg.dataset_path)

    model, tokenizer = load_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg)
    training_args = build_training_arguments(cfg)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
        packing=cfg.training.packing,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        ),
        callbacks=[
            GPUMemoryCallback(),
            CheckpointCleanupCallback(keep_n=2),
            TrainingMetricsCallback(),
        ],
    )

    logger.info("starting qlora fine-tuning")
    trainer.train()

    final_checkpoint = Path(cfg.training.output_dir) / "final"
    trainer.save_model(str(final_checkpoint))
    tokenizer.save_pretrained(str(final_checkpoint))
    logger.info(f"saved final checkpoint to {final_checkpoint}")

    log_gpu_memory(label="training complete")
    return final_checkpoint
