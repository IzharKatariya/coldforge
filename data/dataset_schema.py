from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DatasetDomain(str, Enum):
    LEGAL = "legal"
    FINANCIAL = "financial"


class RawSample(BaseModel):
    instruction: str = Field(..., min_length=10)
    input: Optional[str] = Field(default=None)
    output: str = Field(..., min_length=5)
    domain: DatasetDomain = DatasetDomain.LEGAL
    source: Optional[str] = None

    @field_validator("instruction", "output")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()

    @field_validator("input")
    @classmethod
    def strip_input(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if v else None


class TokenizedSample(BaseModel):
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    source_domain: DatasetDomain


class DatasetStats(BaseModel):
    total_samples: int
    train_samples: int
    val_samples: int
    avg_token_length: float
    max_token_length: int
    domain_distribution: dict[str, int]

    def log_summary(self) -> str:
        lines = [
            f"total={self.total_samples} | train={self.train_samples} | val={self.val_samples}",
            f"avg_tokens={self.avg_token_length:.1f} | max_tokens={self.max_token_length}",
            f"domain_dist={self.domain_distribution}",
        ]
        return " | ".join(lines)
