from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    logger.warning("vllm not installed — inference engine unavailable")


@dataclass
class InferenceRequest:
    request_id: str
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 0.1
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    stop_sequences: list[str] = field(default_factory=list)


@dataclass
class InferenceResult:
    request_id: str
    generated_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str


class VLLMEngine:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 4096,
        max_num_seqs: int = 256,
        quantization: Optional[str] = None,
        dtype: str = "bfloat16",
        enforce_eager: bool = False,
    ) -> None:
        if not VLLM_AVAILABLE:
            raise RuntimeError("vllm not installed — run: pip install vllm")

        self.model_path = model_path
        self._engine: Optional[AsyncLLMEngine] = None
        self._engine_args = AsyncEngineArgs(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            quantization=quantization,
            dtype=dtype,
            enforce_eager=enforce_eager,
            disable_log_requests=True,
        )

    async def initialize(self) -> None:
        logger.info(f"initializing vllm engine: {self.model_path}")
        self._engine = AsyncLLMEngine.from_engine_args(self._engine_args)
        logger.info("vllm engine ready")

    async def generate(self, request: InferenceRequest) -> InferenceResult:
        if self._engine is None:
            raise RuntimeError("engine not initialized — call initialize() first")

        sampling_params = SamplingParams(
            max_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repetition_penalty=request.repetition_penalty,
            stop=request.stop_sequences or [],
        )

        t0 = time.perf_counter()
        generated_text = ""
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "unknown"

        async for output in self._engine.generate(
            request.prompt, sampling_params, request_id=request.request_id
        ):
            if output.finished:
                result = output.outputs[0]
                generated_text = result.text
                completion_tokens = len(result.token_ids)
                prompt_tokens = len(output.prompt_token_ids)
                finish_reason = result.finish_reason

        return InferenceResult(
            request_id=request.request_id,
            generated_text=generated_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=(time.perf_counter() - t0) * 1000,
            finish_reason=finish_reason,
        )

    async def generate_batch(
        self, requests: list[InferenceRequest]
    ) -> list[InferenceResult]:
        tasks = [self.generate(req) for req in requests]
        raw = await asyncio.gather(*tasks, return_exceptions=True)

        results: list[InferenceResult] = []
        for i, r in enumerate(raw):
            if isinstance(r, Exception):
                logger.error(f"request {requests[i].request_id} failed: {r}")
            else:
                results.append(r)
        return results

    async def shutdown(self) -> None:
        if self._engine is not None:
            await self._engine.shutdown_background_tasks()
            self._engine = None
            logger.info("vllm engine shut down")


def make_request(
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    **kwargs: object,
) -> InferenceRequest:
    return InferenceRequest(
        request_id=str(uuid.uuid4()),
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        **kwargs,
    )
