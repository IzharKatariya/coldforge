from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class LoRAConfig:
    r: int = 64
    lora_alpha: int = 16
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
    )
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class BitsAndBytesConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class TrainingArguments:
    output_dir: str = "checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    fp16: bool = False
    bf16: bool = True
    logging_steps: int = 25
    eval_steps: int = 100
    save_steps: int = 200
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    report_to: str = "wandb"
    run_name: str = "coldforge-mistral7b"
    max_seq_length: int = 2048
    packing: bool = True
    dataloader_num_workers: int = 4


@dataclass
class TrainingConfig:
    model_name: str = "mistralai/Mistral-7B-v0.1"
    dataset_path: str = "data/processed"
    hub_model_id: Optional[str] = None
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    bnb: BitsAndBytesConfig = field(default_factory=BitsAndBytesConfig)
    training: TrainingArguments = field(default_factory=TrainingArguments)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainingConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        cfg = cls()
        for top_key in ("model_name", "dataset_path", "hub_model_id", "seed"):
            if top_key in raw:
                setattr(cfg, top_key, raw[top_key])
        if "lora" in raw:
            cfg.lora = LoRAConfig(**raw["lora"])
        if "bnb" in raw:
            cfg.bnb = BitsAndBytesConfig(**raw["bnb"])
        if "training" in raw:
            cfg.training = TrainingArguments(**raw["training"])

        return cfg
