from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class LatencyBenchConfig:
    api_base_url: str = "http://localhost:8000"
    num_warmup_requests: int = 5
    num_bench_requests: int = 100
    prompt: str = (
        "Summarize the key legal obligations under this indemnification clause: "
        "The indemnifying party shall defend, indemnify and hold harmless the "
        "indemnified party from all claims, damages, and costs arising from breach."
    )
    max_new_tokens: int = 128
    temperature: float = 0.1
    request_timeout_s: float = 120.0


@dataclass
class LatencyBenchResult:
    num_requests: int
    min_ms: float
    max_ms: float
    mean_ms: float
    median_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    stdev_ms: float
    error_count: int


async def _single_request(
    client: httpx.AsyncClient,
    config: LatencyBenchConfig,
) -> Optional[float]:
    t0 = time.perf_counter()
    try:
        resp = await client.post(
            f"{config.api_base_url}/v1/generate",
            json={
                "prompt": config.prompt,
                "max_new_tokens": config.max_new_tokens,
                "temperature": config.temperature,
            },
            timeout=config.request_timeout_s,
        )
        resp.raise_for_status()
        return (time.perf_counter() - t0) * 1000
    except Exception as e:
        logger.warning(f"request failed: {e}")
        return None


async def run_latency_bench(config: LatencyBenchConfig) -> LatencyBenchResult:
    async with httpx.AsyncClient() as client:
        logger.info(f"warming up ({config.num_warmup_requests} requests)...")
        for _ in range(config.num_warmup_requests):
            await _single_request(client, config)

        logger.info(
            f"benchmarking ({config.num_bench_requests} sequential requests)..."
        )
        latencies: list[float] = []
        errors = 0

        for i in range(config.num_bench_requests):
            result = await _single_request(client, config)
            if result is not None:
                latencies.append(result)
            else:
                errors += 1
            if (i + 1) % 20 == 0:
                logger.info(f"progress: {i + 1}/{config.num_bench_requests}")

    if not latencies:
        raise RuntimeError("all benchmark requests failed — is the server running?")

    sorted_lat = sorted(latencies)
    n = len(sorted_lat)

    return LatencyBenchResult(
        num_requests=len(latencies),
        min_ms=min(latencies),
        max_ms=max(latencies),
        mean_ms=statistics.mean(latencies),
        median_ms=statistics.median(latencies),
        p50_ms=sorted_lat[int(n * 0.50)],
        p95_ms=sorted_lat[int(n * 0.95)],
        p99_ms=sorted_lat[int(n * 0.99)],
        stdev_ms=statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
        error_count=errors,
    )


def print_latency_report(result: LatencyBenchResult, label: str = "") -> None:
    header = f"Latency Benchmark {'— ' + label if label else ''}"
    print(f"\n{'=' * 55}\n{header}\n{'=' * 55}")
    print(f"  requests : {result.num_requests}")
    print(f"  errors   : {result.error_count}")
    print(f"  min      : {result.min_ms:.1f} ms")
    print(f"  mean     : {result.mean_ms:.1f} ms")
    print(f"  P50      : {result.p50_ms:.1f} ms")
    print(f"  P95      : {result.p95_ms:.1f} ms")
    print(f"  P99      : {result.p99_ms:.1f} ms")
    print(f"  max      : {result.max_ms:.1f} ms")
    print(f"  stdev    : {result.stdev_ms:.1f} ms")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    cfg = LatencyBenchConfig(
        api_base_url=args.url,
        num_bench_requests=args.n,
        max_new_tokens=args.max_tokens,
    )
    result = asyncio.run(run_latency_bench(cfg))
    print_latency_report(result)
