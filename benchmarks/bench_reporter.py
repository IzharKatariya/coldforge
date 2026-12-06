from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from benchmarks.latency_bench import LatencyBenchResult
from benchmarks.throughput_bench import ThroughputLevelResult
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def save_benchmark_report(
    output_dir: Path,
    latency_results: dict[str, LatencyBenchResult],
    throughput_results: dict[str, list[ThroughputLevelResult]],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    lines = ["# COLDFORGE — Benchmark Report", "", "## Latency (Sequential)", ""]

    if latency_results:
        lines.append("| Model | P50 ms | P95 ms | P99 ms | Mean ms | StdDev ms |")
        lines.append("|-------|--------|--------|--------|---------|-----------|")
        for label, r in latency_results.items():
            lines.append(
                f"| {label} | {r.p50_ms:.1f} | {r.p95_ms:.1f} | "
                f"{r.p99_ms:.1f} | {r.mean_ms:.1f} | {r.stdev_ms:.1f} |"
            )

    lines.extend(["", "## Throughput (Concurrent)", ""])
    for label, results in throughput_results.items():
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| Concurrency | RPS | Avg ms | P95 ms | Errors |")
        lines.append("|-------------|-----|--------|--------|--------|")
        for r in results:
            lines.append(
                f"| {r.concurrency} | {r.requests_per_second:.1f} | "
                f"{r.avg_latency_ms:.1f} | {r.p95_latency_ms:.1f} | "
                f"{r.requests_failed} |"
            )
        lines.append("")

    if "finetuned" in latency_results and "quantized" in latency_results:
        ft = latency_results["finetuned"]
        qt = latency_results["quantized"]
        speedup = ft.p50_ms / qt.p50_ms if qt.p50_ms > 0 else 0.0
        lines.extend(
            [
                "## Quantization Impact",
                "",
                f"- P50 speedup after quantization: **{speedup:.2f}x**",
                f"- Fine-tuned P50: {ft.p50_ms:.1f}ms → Quantized P50: {qt.p50_ms:.1f}ms",
            ]
        )

    report_path = output_dir / "benchmark_report.md"
    report_path.write_text("\n".join(lines))

    (output_dir / "benchmark_raw.json").write_text(
        json.dumps(
            {
                "latency": {k: asdict(v) for k, v in latency_results.items()},
                "throughput": {
                    k: [asdict(r) for r in v] for k, v in throughput_results.items()
                },
            },
            indent=2,
        )
    )

    logger.info(f"benchmark report saved to {report_path}")
    return report_path
