from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


def _extract_window(
    context: str, answer_start: int, answer_text: str, window_chars: int = 1200
) -> str:
    # Full CUAD contracts run 10k-40k chars; windowing around the answer span prevents
    # max_seq_length truncation from cutting off the clause before the model ever sees it.
    start = max(0, answer_start - window_chars // 2)
    end = min(len(context), answer_start + len(answer_text) + window_chars // 2)
    return context[start:end].strip()


def build_cuad_jsonl(
    output_path: Path,
    max_samples: int = 1500,
    negative_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    logger.info("loading CUAD dataset from Hugging Face...")
    ds = load_dataset("cuad", split="train", trust_remote_code=True)

    positives: list[dict] = []
    negatives: list[dict] = []

    for row in ds:
        question = (row.get("question") or "").strip()
        context = (row.get("context") or "").strip()
        answers = row.get("answers") or {}
        texts = answers.get("text") or []
        starts = answers.get("answer_start") or []

        if len(question) < 10 or not context:
            continue

        if texts and starts:
            ans_text = texts[0].strip()
            if len(ans_text) < 5:
                continue
            excerpt = _extract_window(context, int(starts[0]), ans_text)
            positives.append(
                {
                    "instruction": f"Extract the exact contract clause answering: {question}",
                    "input": excerpt,
                    "output": ans_text,
                    "domain": "legal",
                    "source": row.get("title", "cuad"),
                }
            )
        elif len(negatives) < int(max_samples * negative_ratio * 2):
            excerpt = context[:1200].strip()
            negatives.append(
                {
                    "instruction": f"Extract the exact contract clause answering: {question}",
                    "input": excerpt,
                    "output": "Not specified in the provided contract excerpt.",
                    "domain": "legal",
                    "source": row.get("title", "cuad"),
                }
            )

    rng.shuffle(positives)
    rng.shuffle(negatives)

    neg_count = min(len(negatives), int(max_samples * negative_ratio))
    pos_count = min(len(positives), max_samples - neg_count)
    records = positives[:pos_count] + negatives[:neg_count]
    rng.shuffle(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(
        f"wrote {len(records)} CUAD samples ({pos_count} positive, {neg_count} negative) to {output_path}"
    )
    return output_path


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/dataset.jsonl")
    parser.add_argument("--max-samples", type=int, default=1500)
    args = parser.parse_args()
    build_cuad_jsonl(Path(args.output), max_samples=args.max_samples)
