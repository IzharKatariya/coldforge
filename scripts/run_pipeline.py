from __future__ import annotations

import argparse
from pathlib import Path

from data.prepare_dataset import prepare_dataset
from evaluation.compare_models import run_full_comparison
from inference.quantize import run_quantization_pipeline
from scripts.push_to_hub import push_lora_adapter_to_hub
from training.qlora_trainer import train
from training.training_config import TrainingConfig
from utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COLDFORGE end-to-end pipeline")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--data-path", default="data/raw/dataset.jsonl")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-quantization", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-hub-push", action="store_true")
    parser.add_argument("--quant-method", choices=["gptq", "awq"], default="awq")
    parser.add_argument("--eval-samples", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    cfg = TrainingConfig.from_yaml(Path(args.config))
    output_base = Path("artifacts")
    output_base.mkdir(exist_ok=True)

    processed_path = Path("data/processed")
    if not processed_path.exists():
        logger.info("stage 1: preparing dataset")
        _, stats = prepare_dataset(
            data_path=Path(args.data_path),
            output_dir=processed_path,
            tokenizer_name=cfg.model_name,
            max_seq_len=cfg.training.max_seq_length,
        )
        logger.info(f"dataset stats: {stats.log_summary()}")
    else:
        logger.info("stage 1: processed dataset exists, skipping")

    adapter_path: Path
    if not args.skip_training:
        logger.info("stage 2: qlora fine-tuning")
        cfg.dataset_path = str(processed_path)
        adapter_path = train(cfg)
    else:
        adapter_path = Path(cfg.training.output_dir) / "final"
        logger.info(f"stage 2: skipped — using {adapter_path}")

    quant_paths: dict[str, Path]
    if not args.skip_quantization:
        logger.info(f"stage 3: merge + {args.quant_method} quantization")
        quant_paths = run_quantization_pipeline(
            base_model_name=cfg.model_name,
            adapter_path=adapter_path,
            output_base=output_base,
            method=args.quant_method,
        )
    else:
        quant_paths = {
            "merged": output_base / "merged",
            "quantized": output_base / f"quantized_{args.quant_method}",
        }
        logger.info("stage 3: skipped")

    if not args.skip_eval:
        logger.info("stage 4: model comparison evaluation")
        run_full_comparison(
            base_model_name=cfg.model_name,
            finetuned_model_path=str(quant_paths.get("merged", "")),
            quantized_model_path=str(quant_paths.get("quantized", "")),
            dataset_path=str(processed_path),
            output_dir=Path("evaluation/results"),
            max_samples=args.eval_samples,
        )
    else:
        logger.info("stage 4: skipped")

    if not args.skip_hub_push and cfg.hub_model_id:
        logger.info(f"stage 5: hub push → {cfg.hub_model_id}")
        url = push_lora_adapter_to_hub(
            adapter_path=adapter_path,
            hub_model_id=cfg.hub_model_id,
            base_model_name=cfg.model_name,
        )
        logger.info(f"hub push complete: {url}")
    else:
        logger.info("stage 5: skipped")

    logger.info("pipeline complete")


if __name__ == "__main__":
    main()
