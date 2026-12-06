from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from data.dataset_schema import DatasetDomain
from evaluation.evaluator import EvalConfig, EvalResults, evaluate_model
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def run_full_comparison(
    base_model_name: str,
    finetuned_model_path: str,
    quantized_model_path: str,
    dataset_path: str,
    output_dir: Path,
    domain: DatasetDomain = DatasetDomain.LEGAL,
    max_samples: int = 200,
    run_bertscore: bool = True,
) -> dict[str, EvalResults]:
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        EvalConfig(
            model_path=base_model_name,
            model_label="Base Mistral-7B",
            dataset_path=dataset_path,
            domain=domain,
            max_samples=max_samples,
            run_bertscore=run_bertscore,
        ),
        EvalConfig(
            model_path=finetuned_model_path,
            model_label="Fine-Tuned (LoRA merged)",
            dataset_path=dataset_path,
            domain=domain,
            max_samples=max_samples,
            run_bertscore=run_bertscore,
        ),
        EvalConfig(
            model_path=quantized_model_path,
            model_label="Quantized (AWQ 4-bit)",
            dataset_path=dataset_path,
            domain=domain,
            max_samples=max_samples,
            run_bertscore=run_bertscore,
        ),
    ]

    all_results: dict[str, EvalResults] = {}
    for cfg in configs:
        logger.info(f"{'=' * 50}\n{cfg.model_label}\n{'=' * 50}")
        try:
            all_results[cfg.model_label] = evaluate_model(cfg)
        except Exception as e:
            logger.error(f"eval failed for {cfg.model_label}: {e}", exc_info=True)

    (output_dir / "eval_results.json").write_text(
        json.dumps({k: asdict(v) for k, v in all_results.items()}, indent=2)
    )

    report = _build_markdown_report(all_results)
    (output_dir / "comparison_report.md").write_text(report)
    logger.info(f"report saved to {output_dir}/comparison_report.md")
    return all_results


def _build_markdown_report(results: dict[str, EvalResults]) -> str:
    lines = [
        "# COLDFORGE — Model Comparison Report",
        "",
        "## Summary",
        "",
        "| Metric | " + " | ".join(results.keys()) + " |",
        "|--------|" + "|".join(["-----"] * len(results)) + "|",
    ]

    metrics = [
        ("ROUGE-1 F1", "rouge1_f", ".4f"),
        ("ROUGE-2 F1", "rouge2_f", ".4f"),
        ("ROUGE-L F1", "rougeL_f", ".4f"),
        ("BERTScore F1", "bertscore_f1", ".4f"),
        ("Perplexity", "perplexity", ".2f"),
        ("Domain F1", "domain_f1", ".4f"),
        ("Avg Latency ms", "avg_inference_latency_ms", ".1f"),
    ]

    for label, field_name, fmt in metrics:
        row = f"| {label} |"
        for r in results.values():
            val = getattr(r, field_name)
            row += f" {'N/A' if val is None else f'{val:{fmt}}'} |"
        lines.append(row)

    lines.extend(["", "## Delta vs Base", ""])

    if "Base Mistral-7B" in results:
        base = results["Base Mistral-7B"]
        for label, r in results.items():
            if label == "Base Mistral-7B":
                continue
            rouge_delta = r.rougeL_f - base.rougeL_f
            lat_delta = r.avg_inference_latency_ms - base.avg_inference_latency_ms
            lines.append(
                f"**{label}**: ROUGE-L Δ={rouge_delta:+.4f} | Latency Δ={lat_delta:+.1f}ms"
            )

    return "\n".join(lines)
