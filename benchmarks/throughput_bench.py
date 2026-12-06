from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass, field

import httpx

from utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ThroughputBenchConfig:
    api_base_url: str = "http://localhost:8000"
    concurrency_levels: list[int] = field(default_factory=lambda: [1, 4, 8, 16, 32])
    requests_per_level: int = 50
    prompt: str = (
        "Analyze the financial covenant in this term loan agreement and "
        "identify any triggers that could cause a default event."
    )
    max_new_tokens: int = 128
    temperature: float = 0.1
    request_timeout_s: float = 300.0


@dataclass
class ThroughputLevelResult:
    concurrency: int
    requests_completed: int
    requests_failed: int
    total_time_s: float
    requests_per_second: float
    avg_latency_ms: float
    p95_latency_ms: float


async def _concurrent_requests(
    client: httpx.AsyncClient,
    config: ThroughputBenchConfig,
    concurrency: int,
    n_requests: int,
) -> ThroughputLevelResult:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def one_request() -> None:
        nonlocal errors
        async with semaphore:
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
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception as e:
                errors += 1
                logger.debug(f"request error at concurrency={concurrency}: {e}")

    t_start = time.perf_counter()
    await asyncio.gather(*[one_request() for _ in range(n_requests)])
    total_time = time.perf_counter() - t_start

    rps = len(latencies) / total_time if total_time > 0 else 0.0
    avg_lat = statistics.mean(latencies) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p95 = sorted_lat[int(len(sorted_lat) * 0.95)] if sorted_lat else 0.0

    return ThroughputLevelResult(
        concurrency=concurrency,
        requests_completed=len(latencies),
        requests_failed=errors,
        total_time_s=total_time,
        requests_per_second=rps,
        avg_latency_ms=avg_lat,
        p95_latency_ms=p95,
    )


async def run_throughput_bench(
    config: ThroughputBenchConfig,
) -> list[ThroughputLevelResult]:
    results = []
    async with httpx.AsyncClient() as client:
        logger.info("warmup pass...")
        await _concurrent_requests(client, config, 1, 5)

        for concurrency in config.concurrency_levels:
            logger.info(f"testing concurrency={concurrency}...")
            result = await _concurrent_requests(
                client, config, concurrency, config.requests_per_level
            )
            results.append(result)
            logger.info(
                f"  RPS={result.requests_per_second:.1f} | "
                f"avg_lat={result.avg_latency_ms:.1f}ms | "
                f"errors={result.requests_failed}"
            )

    return results


def print_throughput_report(results: list[ThroughputLevelResult]) -> None:
    print(f"\n{'=' * 70}\nThroughput Benchmark\n{'=' * 70}")
    print(f"{'Concurrency':>12} {'RPS':>8} {'Avg ms':>10} {'P95 ms':>10} {'Errors':>7}")
    print(f"{'-' * 70}")
    for r in results:
        print(
            f"{r.concurrency:>12} {r.requests_per_second:>8.1f} "
            f"{r.avg_latency_ms:>10.1f} {r.p95_latency_ms:>10.1f} "
            f"{r.requests_failed:>7}"
        )
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()

    cfg = ThroughputBenchConfig(
        api_base_url=args.url,
        concurrency_levels=args.concurrency,
        requests_per_level=args.n,
    )
    results = asyncio.run(run_throughput_bench(cfg))
    print_throughput_report(results)
