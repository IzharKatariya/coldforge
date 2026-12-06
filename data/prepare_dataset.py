from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizer

from data.dataset_schema import DatasetStats, RawSample
from utils.logging_utils import get_logger

logger = get_logger(__name__)

PROMPT_WITH_INPUT = """### Instruction:
{instruction}

### Input:
{context}

### Response:
{output}"""

PROMPT_NO_INPUT = """### Instruction:
{instruction}

### Response:
{output}"""


def format_prompt(sample: RawSample) -> str:
    if sample.input and sample.input.strip():
        return PROMPT_WITH_INPUT.format(
            instruction=sample.instruction,
            context=sample.input,
            output=sample.output,
        )
    return PROMPT_NO_INPUT.format(
        instruction=sample.instruction,
        output=sample.output,
    )


def format_prompt_no_output(sample: RawSample) -> str:
    """Same as format_prompt but with an empty output — used to compute the
    instruction prefix length for loss masking."""
    empty = RawSample(
        instruction=sample.instruction,
        input=sample.input,
        output="",
        domain=sample.domain,
    )
    return format_prompt(empty).rstrip()


def load_raw_dataset(data_path: Path) -> list[RawSample]:
    samples: list[RawSample] = []
    skipped = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                samples.append(RawSample(**raw))
            except Exception as e:
                logger.warning(f"line {line_num} skipped: {e}")
                skipped += 1

    logger.info(f"loaded {len(samples)} samples, skipped {skipped}")
    if not samples:
        raise ValueError(f"no valid samples found in {data_path}")
    return samples


def tokenize_and_pack(
    samples: list[RawSample],
    tokenizer: PreTrainedTokenizer,
    max_seq_len: int = 2048,
    mask_instruction_loss: bool = True,
) -> list[dict]:
    tokenized: list[dict] = []

    for sample in samples:
        full_text = format_prompt(sample)
        full_enc = tokenizer(
            full_text,
            max_length=max_seq_len,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        input_ids: list[int] = full_enc["input_ids"]
        attention_mask: list[int] = full_enc["attention_mask"]
        labels: list[int] = list(input_ids)

        if mask_instruction_loss:
            instruction_prefix = format_prompt_no_output(sample)
            instr_enc = tokenizer(
                instruction_prefix,
                max_length=max_seq_len,
                truncation=True,
                padding=False,
                return_tensors=None,
            )
            instr_len = len(instr_enc["input_ids"])
            labels[:instr_len] = [-100] * instr_len

        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "source_domain": sample.domain.value,
            }
        )

    return tokenized


def compute_stats(
    samples: list[RawSample],
    tokenized: list[dict],
    train_size: int,
    val_size: int,
) -> DatasetStats:
    token_lengths = [len(t["input_ids"]) for t in tokenized]
    domain_dist: dict[str, int] = {}
    for s in samples:
        domain_dist[s.domain.value] = domain_dist.get(s.domain.value, 0) + 1

    return DatasetStats(
        total_samples=len(samples),
        train_samples=train_size,
        val_samples=val_size,
        avg_token_length=sum(token_lengths) / len(token_lengths),
        max_token_length=max(token_lengths),
        domain_distribution=domain_dist,
    )


def prepare_dataset(
    data_path: Path,
    output_dir: Path,
    tokenizer_name: str,
    max_seq_len: int = 2048,
    val_split: float = 0.1,
    seed: int = 42,
    mask_instruction_loss: bool = True,
) -> tuple[DatasetDict, DatasetStats]:
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    raw_samples = load_raw_dataset(data_path)
    random.shuffle(raw_samples)

    val_count = max(1, int(len(raw_samples) * val_split))
    val_samples = raw_samples[:val_count]
    train_samples = raw_samples[val_count:]

    logger.info(f"train={len(train_samples)} | val={len(val_samples)}")

    train_tok = tokenize_and_pack(
        train_samples, tokenizer, max_seq_len, mask_instruction_loss
    )
    val_tok = tokenize_and_pack(
        val_samples, tokenizer, max_seq_len, mask_instruction_loss
    )

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_tok),
            "validation": Dataset.from_list(val_tok),
        }
    )
    dataset_dict.save_to_disk(str(output_dir))
    logger.info(f"dataset saved to {output_dir}")

    stats = compute_stats(
        raw_samples, train_tok + val_tok, len(train_samples), val_count
    )
    logger.info(stats.log_summary())
    return dataset_dict, stats
