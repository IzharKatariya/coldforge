from __future__ import annotations

import asyncio
import sys
import types
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest


def _install_vllm_mock():
    mock_vllm = types.ModuleType("vllm")
    mock_vllm.AsyncEngineArgs = MagicMock()
    mock_vllm.AsyncLLMEngine = MagicMock()
    mock_vllm.SamplingParams = MagicMock()
    sys.modules["vllm"] = mock_vllm


_install_vllm_mock()

from inference.vllm_engine import (
    InferenceRequest,
    InferenceResult,
    VLLMEngine,
    make_request,
)


def _make_result(
    request_id: str | None = None, latency_ms: float = 100.0
) -> InferenceResult:
    return InferenceResult(
        request_id=request_id or str(uuid.uuid4()),
        generated_text="The indemnification clause creates joint and several liability.",
        prompt_tokens=32,
        completion_tokens=14,
        latency_ms=latency_ms,
        finish_reason="stop",
    )


@pytest.fixture
def mock_vllm_output():
    output_token = MagicMock()
    output_token.text = (
        "The indemnification clause creates joint and several liability."
    )
    output_token.token_ids = list(range(14))
    output_token.finish_reason = "stop"

    final_output = MagicMock()
    final_output.finished = True
    final_output.outputs = [output_token]
    final_output.prompt_token_ids = list(range(32))
    return final_output


@pytest.fixture
def engine_with_mock_llm(mock_vllm_output):
    engine = VLLMEngine(model_path="fake/model")

    async def fake_generate(prompt, sampling_params, request_id):
        yield mock_vllm_output

    mock_llm = MagicMock()
    mock_llm.generate = fake_generate
    mock_llm.shutdown_background_tasks = AsyncMock()
    engine._engine = mock_llm
    return engine


def test_make_request_assigns_uuid():
    r = make_request("What is EBITDA?")
    assert len(r.request_id) == 36


def test_make_request_defaults():
    r = make_request("Define indemnification.")
    assert r.temperature == 0.1
    assert r.max_new_tokens == 512


def test_make_request_kwargs_pass_through():
    r = make_request("Summarize this clause.", max_new_tokens=128, temperature=0.5)
    assert r.max_new_tokens == 128
    assert r.temperature == 0.5


@pytest.mark.asyncio
async def test_generate_returns_inference_result(engine_with_mock_llm):
    req = make_request("What are the payment obligations under this agreement?")
    result = await engine_with_mock_llm.generate(req)
    assert isinstance(result, InferenceResult)
    assert result.request_id == req.request_id
    assert result.prompt_tokens == 32
    assert result.completion_tokens == 14
    assert result.finish_reason == "stop"
    assert result.latency_ms > 0


@pytest.mark.asyncio
async def test_generate_raises_if_not_initialized():
    engine = VLLMEngine(model_path="fake/model")
    req = make_request("test prompt")
    with pytest.raises(RuntimeError, match="not initialized"):
        await engine.generate(req)


@pytest.mark.asyncio
async def test_generate_batch_returns_all_results(engine_with_mock_llm):
    requests = [make_request(f"Question {i}") for i in range(4)]
    results = await engine_with_mock_llm.generate_batch(requests)
    assert len(results) == 4


@pytest.mark.asyncio
async def test_generate_batch_skips_failed_requests(engine_with_mock_llm):
    good_req = make_request("What is force majeure?")
    bad_req = make_request("bad prompt")
    original = engine_with_mock_llm.generate

    async def patched(req: InferenceRequest) -> InferenceResult:
        if req.request_id == bad_req.request_id:
            raise RuntimeError("simulated vllm failure")
        return await original(req)

    engine_with_mock_llm.generate = patched
    results = await engine_with_mock_llm.generate_batch([good_req, bad_req])
    assert len(results) == 1
    assert results[0].request_id == good_req.request_id


@pytest.mark.asyncio
async def test_batch_processor_submit_and_receive():
    from inference.batch_processor import BatchConfig, DynamicBatchProcessor

    engine = MagicMock(spec=VLLMEngine)

    async def fake_batch(requests):
        return [_make_result(request_id=r.request_id) for r in requests]

    engine.generate_batch = fake_batch
    processor = DynamicBatchProcessor(
        engine, BatchConfig(max_batch_size=8, max_wait_ms=50.0)
    )
    await processor.start()

    try:
        req = InferenceRequest(
            request_id="test-submit", prompt="What is a leveraged buyout?"
        )
        result = await asyncio.wait_for(processor.submit(req), timeout=5.0)
        assert result.request_id == "test-submit"
    finally:
        await processor.stop()


@pytest.mark.asyncio
async def test_batch_processor_fails_all_futures_on_engine_error():
    from inference.batch_processor import BatchConfig, DynamicBatchProcessor

    engine = MagicMock(spec=VLLMEngine)
    engine.generate_batch = AsyncMock(side_effect=RuntimeError("CUDA OOM"))
    processor = DynamicBatchProcessor(
        engine, BatchConfig(max_batch_size=8, max_wait_ms=50.0)
    )
    await processor.start()

    try:
        req = make_request("What is a credit default swap?")
        with pytest.raises(RuntimeError, match="CUDA OOM"):
            await asyncio.wait_for(processor.submit(req), timeout=5.0)
    finally:
        await processor.stop()


def test_inference_request_fields():
    req = InferenceRequest(
        request_id="abc-123",
        prompt="Summarize this contract.",
        max_new_tokens=256,
        temperature=0.2,
        stop_sequences=["###"],
    )
    assert req.stop_sequences == ["###"]
    assert req.repetition_penalty == 1.1


def test_inference_result_fields():
    r = _make_result(request_id="xyz", latency_ms=342.5)
    assert r.latency_ms == 342.5
    assert r.finish_reason == "stop"
