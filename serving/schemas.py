from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=100)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    stop_sequences: Optional[list[str]] = None

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("prompt cannot be empty or whitespace only")
        return stripped


class GenerateResponse(BaseModel):
    request_id: str
    generated_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str


class BatchGenerateRequest(BaseModel):
    requests: list[GenerateRequest] = Field(..., min_length=1, max_length=64)


class BatchGenerateResponse(BaseModel):
    results: list[GenerateResponse]
    total_latency_ms: float
    batch_size: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_memory_allocated_gb: float
    gpu_memory_reserved_gb: float


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_throughput_tokens_per_sec: float


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
