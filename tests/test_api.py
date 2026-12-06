from __future__ import annotations

import os
import sys
import types
from unittest.mock import AsyncMock, MagicMock

os.environ["TESTING"] = "true"


def _install_vllm_mock():
    mock_vllm = types.ModuleType("vllm")
    mock_vllm.AsyncEngineArgs = MagicMock()
    mock_vllm.AsyncLLMEngine = MagicMock()
    mock_vllm.SamplingParams = MagicMock()
    sys.modules["vllm"] = mock_vllm


_install_vllm_mock()

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    engine.initialize = AsyncMock()
    engine.shutdown = AsyncMock()
    return engine


@pytest.fixture
def mock_batch_processor(mock_engine):
    from inference.batch_processor import DynamicBatchProcessor
    from inference.vllm_engine import InferenceResult

    processor = MagicMock(spec=DynamicBatchProcessor)
    processor.start = AsyncMock()
    processor.stop = AsyncMock()
    processor.submit = AsyncMock(
        return_value=InferenceResult(
            request_id="test-id",
            generated_text="This indemnification clause creates joint and several liability.",
            prompt_tokens=42,
            completion_tokens=15,
            latency_ms=250.0,
            finish_reason="stop",
        )
    )
    return processor


@pytest.fixture
def client(mock_engine, mock_batch_processor):
    with __import__("unittest.mock", fromlist=["patch"]).patch(
        "serving.api._engine", mock_engine
    ), __import__("unittest.mock", fromlist=["patch"]).patch(
        "serving.api._batch_processor", mock_batch_processor
    ):
        from serving.api import app

        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


def test_health_returns_200(client):
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ready_returns_200(client):
    resp = client.get("/v1/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


def test_generate_valid_request(client):
    resp = client.post(
        "/v1/generate",
        json={"prompt": "Summarize the indemnification clause.", "max_new_tokens": 128},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "generated_text" in body
    assert body["prompt_tokens"] > 0


def test_generate_rejects_empty_prompt(client):
    resp = client.post("/v1/generate", json={"prompt": "   ", "max_new_tokens": 128})
    assert resp.status_code == 422


def test_generate_rejects_bad_temperature(client):
    resp = client.post(
        "/v1/generate", json={"prompt": "What is EBITDA?", "temperature": 5.0}
    )
    assert resp.status_code == 422


def test_generate_rejects_excessive_tokens(client):
    resp = client.post(
        "/v1/generate", json={"prompt": "What is EBITDA?", "max_new_tokens": 99999}
    )
    assert resp.status_code == 422


def test_metrics_shape(client):
    resp = client.get("/v1/metrics")
    assert resp.status_code == 200
    for field in [
        "total_requests",
        "total_errors",
        "avg_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
    ]:
        assert field in resp.json()


def test_batch_valid(client):
    resp = client.post(
        "/v1/batch",
        json={
            "requests": [
                {"prompt": "What is EBITDA?", "max_new_tokens": 64},
                {"prompt": "Define indemnification.", "max_new_tokens": 64},
            ]
        },
    )
    assert resp.status_code == 200
    assert "results" in resp.json()


def test_request_id_header_present(client):
    resp = client.get("/v1/health")
    assert "x-request-id" in resp.headers
    assert "x-latency-ms" in resp.headers


def test_batch_rejects_empty_list(client):
    resp = client.post("/v1/batch", json={"requests": []})
    assert resp.status_code == 422


def test_batch_rejects_oversized_list(client):
    resp = client.post(
        "/v1/batch",
        json={"requests": [{"prompt": "test", "max_new_tokens": 64}] * 65},
    )
    assert resp.status_code == 422
