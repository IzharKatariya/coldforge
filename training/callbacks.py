from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from utils.logging_utils import get_logger

logger = get_logger(__name__)


class GPUMemoryCallback(TrainerCallback):
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                logger.info(
                    f"step={state.global_step} | "
                    f"gpu_alloc={allocated:.2f}GB | gpu_reserved={reserved:.2f}GB"
                )
        except Exception:
            pass


class CheckpointCleanupCallback(TrainerCallback):
    def __init__(self, keep_n: int = 2) -> None:
        self.keep_n = keep_n

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not state.best_model_checkpoint:
            return

        output_dir = Path(args.output_dir)
        checkpoints = sorted(
            [d for d in output_dir.iterdir() if d.is_dir() and "checkpoint" in d.name],
            key=lambda d: d.stat().st_mtime,
        )

        to_keep = {Path(state.best_model_checkpoint)}
        for ckpt in checkpoints[-self.keep_n :]:
            to_keep.add(ckpt)

        for ckpt in checkpoints:
            if ckpt not in to_keep:
                logger.info(f"removing checkpoint: {ckpt}")
                shutil.rmtree(ckpt, ignore_errors=True)


class TrainingMetricsCallback(TrainerCallback):
    def __init__(self) -> None:
        self.train_losses: list[float] = []
        self.eval_losses: list[float] = []

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return
        if "loss" in logs:
            self.train_losses.append(logs["loss"])
        if "eval_loss" in logs:
            self.eval_losses.append(logs["eval_loss"])

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        best_eval = min(self.eval_losses) if self.eval_losses else None
        final_train = self.train_losses[-1] if self.train_losses else None
        logger.info(
            f"training complete | "
            f"final_train_loss={final_train:.4f if final_train else 'N/A'} | "
            f"best_eval_loss={best_eval:.4f if best_eval else 'N/A'}"
        )
