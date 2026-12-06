from __future__ import annotations

import asyncio
import os
import statistics
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request

from inference.batch_processor import BatchConfig, DynamicBatchProcessor
from inference.groq_engine import GroqEngine
from inference.vllm_engine import InferenceRequest, VLLMEngine
from serving.middleware import ErrorNormalizationMiddleware, RequestTimingMiddleware
from serving.schemas import (
    BatchGenerateRequest,
    BatchGenerateResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    MetricsResponse,
)
from utils.logging_utils import get_logger

logger = get_logger(__name__)

_latency_window: deque[float] = deque(maxlen=1000)
_throughput_window: deque[float] = deque(maxlen=1000)
_total_requests: int = 0
_total_errors: int = 0

_engine: VLLMEngine | GroqEngine | None = None
_batch_processor: DynamicBatchProcessor | None = None


def _get_gpu_memory_gb() -> tuple[float, float]:
    try:
        import torch

        if torch.cuda.is_available():
            return (
                round(torch.cuda.memory_allocated() / 1e9, 3),
                round(torch.cuda.memory_reserved() / 1e9, 3),
            )
    except ImportError:
        pass
    return 0.0, 0.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _engine, _batch_processor

    if os.environ.get("TESTING") == "true":
        yield
        return

    backend = os.environ.get("INFERENCE_BACKEND", "vllm").strip().lower()

    if backend == "groq":
        groq_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        logger.info(f"initializing groq backend: {groq_model}")
        _engine = GroqEngine(model=groq_model)
    else:
        model_path = os.environ.get("MODEL_PATH", "artifacts/quantized_awq")
        quantization = os.environ.get("QUANTIZATION", "awq")
        gpu_memory_util = float(os.environ.get("GPU_MEMORY_UTIL", "0.90"))

        logger.info(f"loading model from: {model_path}")
        _engine = VLLMEngine(
            model_path=model_path,
            gpu_memory_utilization=gpu_memory_util,
            quantization=quantization if quantization != "none" else None,
            max_model_len=4096,
            max_num_seqs=256,
        )

    await _engine.initialize()

    _batch_processor = DynamicBatchProcessor(
        _engine,
        BatchConfig(
            max_batch_size=int(os.environ.get("MAX_BATCH_SIZE", "32")),
            max_wait_ms=float(os.environ.get("MAX_WAIT_MS", "20")),
        ),
    )
    await _batch_processor.start()

    logger.info(f"coldforge api ready (backend={backend})")
    yield

    logger.info("shutting down...")
    if _batch_processor:
        await _batch_processor.stop()
    if _engine:
        await _engine.shutdown()


app = FastAPI(title="COLDFORGE Inference API", version="1.0.0", lifespan=lifespan)
app.add_middleware(ErrorNormalizationMiddleware)
app.add_middleware(RequestTimingMiddleware)


@app.get("/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    gpu_alloc, gpu_reserved = _get_gpu_memory_gb()
    return HealthResponse(
        status="ok",
        model_loaded=_engine is not None,
        gpu_memory_allocated_gb=gpu_alloc,
        gpu_memory_reserved_gb=gpu_reserved,
    )


@app.get("/v1/ready")
async def ready() -> dict:
    if _engine is None or _batch_processor is None:
        raise HTTPException(status_code=503, detail="model not ready")
    return {"status": "ready"}


@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, raw_request: Request) -> GenerateResponse:
    global _total_requests, _total_errors

    if _batch_processor is None:
        raise HTTPException(status_code=503, detail="inference engine not initialized")

    _total_requests += 1
    request_id = getattr(raw_request.state, "request_id", str(uuid.uuid4()))

    inference_req = InferenceRequest(
        request_id=request_id,
        prompt=request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        repetition_penalty=request.repetition_penalty,
        stop_sequences=request.stop_sequences or [],
    )

    try:
        result = await _batch_processor.submit(inference_req)
    except Exception as e:
        _total_errors += 1
        logger.error(f"inference failed for {request_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    _latency_window.append(result.latency_ms)
    if result.latency_ms > 0:
        _throughput_window.append(
            result.completion_tokens / (result.latency_ms / 1000.0)
        )

    return GenerateResponse(
        request_id=result.request_id,
        generated_text=result.generated_text,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        latency_ms=result.latency_ms,
        finish_reason=result.finish_reason,
    )


@app.post("/v1/batch", response_model=BatchGenerateResponse)
async def batch_generate(
    request: BatchGenerateRequest, raw_request: Request
) -> BatchGenerateResponse:
    global _total_requests, _total_errors

    if _batch_processor is None:
        raise HTTPException(status_code=503, detail="inference engine not initialized")

    _total_requests += len(request.requests)
    t0 = time.perf_counter()

    tasks = [
        _batch_processor.submit(
            InferenceRequest(
                request_id=str(uuid.uuid4()),
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                stop_sequences=req.stop_sequences or [],
            )
        )
        for req in request.requests
    ]

    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
    total_latency_ms = (time.perf_counter() - t0) * 1000

    results: list[GenerateResponse] = []
    for r in raw_results:
        if isinstance(r, Exception):
            _total_errors += 1
            logger.error(f"batch item failed: {r}")
            continue
        _latency_window.append(r.latency_ms)
        results.append(
            GenerateResponse(
                request_id=r.request_id,
                generated_text=r.generated_text,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                latency_ms=r.latency_ms,
                finish_reason=r.finish_reason,
            )
        )

    return BatchGenerateResponse(
        results=results,
        total_latency_ms=total_latency_ms,
        batch_size=len(results),
    )


@app.get("/v1/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    latencies = sorted(_latency_window)
    throughputs = list(_throughput_window)
    n = len(latencies)

    if not latencies:
        return MetricsResponse(
            total_requests=_total_requests,
            total_errors=_total_errors,
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
            avg_throughput_tokens_per_sec=0.0,
        )

    return MetricsResponse(
        total_requests=_total_requests,
        total_errors=_total_errors,
        avg_latency_ms=statistics.mean(latencies),
        p50_latency_ms=latencies[int(n * 0.50)],
        p95_latency_ms=latencies[int(n * 0.95)],
        p99_latency_ms=latencies[int(n * 0.99)],
        avg_throughput_tokens_per_sec=statistics.mean(throughputs)
        if throughputs
        else 0.0,
    )
