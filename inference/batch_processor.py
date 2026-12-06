from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

from inference.vllm_engine import InferenceRequest, InferenceResult, VLLMEngine
from utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BatchConfig:
    max_batch_size: int = 32
    max_wait_ms: float = 20.0
    max_queue_size: int = 1000


@dataclass
class _PendingRequest:
    request: InferenceRequest
    future: asyncio.Future
    enqueue_time: float = field(default_factory=time.perf_counter)


class DynamicBatchProcessor:
    def __init__(self, engine: VLLMEngine, config: BatchConfig | None = None) -> None:
        self._engine = engine
        self._config = config or BatchConfig()
        self._queue: asyncio.Queue[_PendingRequest] = asyncio.Queue(
            maxsize=self._config.max_queue_size
        )
        self._running = False
        self._worker_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self._running = True
        self._worker_task = asyncio.create_task(self._batch_worker())
        logger.info(
            f"batch processor started | "
            f"max_batch={self._config.max_batch_size} | "
            f"max_wait={self._config.max_wait_ms}ms"
        )

    async def stop(self) -> None:
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def submit(self, request: InferenceRequest) -> InferenceResult:
        if self._queue.full():
            raise RuntimeError(
                f"inference queue full ({self._config.max_queue_size} pending) — "
                "scale horizontally or increase max_queue_size"
            )

        future: asyncio.Future = asyncio.get_event_loop().create_future()
        await self._queue.put(_PendingRequest(request=request, future=future))
        return await future

    async def _batch_worker(self) -> None:
        while self._running:
            batch: list[_PendingRequest] = []

            try:
                first = await asyncio.wait_for(self._queue.get(), timeout=0.1)
                batch.append(first)
            except asyncio.TimeoutError:
                continue

            deadline = batch[0].enqueue_time + (self._config.max_wait_ms / 1000.0)
            while len(batch) < self._config.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(item)
                except asyncio.TimeoutError:
                    break

            await self._process_batch(batch)

    async def _process_batch(self, batch: list[_PendingRequest]) -> None:
        requests = [p.request for p in batch]
        logger.debug(f"processing batch of {len(requests)}")

        try:
            results = await self._engine.generate_batch(requests)
            result_map = {r.request_id: r for r in results}

            for pending in batch:
                result = result_map.get(pending.request.request_id)
                if result is not None:
                    pending.future.set_result(result)
                else:
                    pending.future.set_exception(
                        RuntimeError(
                            f"no result returned for {pending.request.request_id}"
                        )
                    )
        except Exception as e:
            for pending in batch:
                if not pending.future.done():
                    pending.future.set_exception(e)
            logger.error(f"batch failed: {e}", exc_info=True)
