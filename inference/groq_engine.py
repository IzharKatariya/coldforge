from __future__ import annotations

import asyncio
import os
import time

import httpx

from inference.vllm_engine import InferenceRequest, InferenceResult
from utils.logging_utils import get_logger

logger = get_logger(__name__)


class GroqEngine:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "openai/gpt-oss-120b",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_s: float = 60.0,
        max_concurrency: int = 8,
        system_prompt: str = "You are a precise legal and financial contract analysis assistant.",
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_concurrency = max_concurrency
        self.system_prompt = system_prompt
        self._client: httpx.AsyncClient | None = None
        self._semaphore: asyncio.Semaphore | None = None

    async def initialize(self) -> None:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(self.timeout_s),
        )
        logger.info(f"groq inference engine initialized: {self.model}")

    async def generate(self, request: InferenceRequest) -> InferenceResult:
        if self._client is None or self._semaphore is None:
            raise RuntimeError("engine not initialized")

        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
            "max_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.stop_sequences:
            payload["stop"] = request.stop_sequences[:4]

        t0 = time.perf_counter()
        async with self._semaphore:
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = data["choices"][0]
        usage = data.get("usage", {})
        return InferenceResult(
            request_id=request.request_id,
            generated_text=choice["message"]["content"] or "",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def generate_batch(
        self, requests: list[InferenceRequest]
    ) -> list[InferenceResult]:
        raw_results = await asyncio.gather(
            *(self.generate(req) for req in requests),
            return_exceptions=True,
        )
        results: list[InferenceResult] = []
        for req, res in zip(requests, raw_results):
            if isinstance(res, Exception):
                logger.error(f"groq batch request {req.request_id} failed: {res}")
                continue
            results.append(res)
        return results

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
