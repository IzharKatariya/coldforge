from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.dataset_schema import DatasetDomain, RawSample
from data.prepare_dataset import format_prompt, load_raw_dataset


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def sample_jsonl(tmp_path: Path) -> Path:
    records = [
        {
            "instruction": "What are the key obligations under this indemnification clause?",
            "input": "The indemnifying party shall defend and hold harmless...",
            "output": "The key obligations are: defend, indemnify, and hold harmless.",
            "domain": "legal",
        },
        {
            "instruction": "Summarize the financial covenant in this term sheet.",
            "output": "The covenant requires maintaining a minimum DSCR of 1.25x.",
            "domain": "financial",
        },
    ]
    p = tmp_path / "test.jsonl"
    _write_jsonl(p, records)
    return p


@pytest.fixture
def bad_jsonl(tmp_path: Path) -> Path:
    lines = [
        json.dumps(
            {
                "instruction": "Valid instruction text here",
                "output": "Valid output here",
                "domain": "legal",
            }
        ),
        "not json at all {{{",
        json.dumps({"instruction": "hi", "output": "ok", "domain": "legal"}),
        json.dumps({"output": "missing instruction", "domain": "legal"}),
    ]
    p = tmp_path / "bad.jsonl"
    p.write_text("\n".join(lines))
    return p


def test_raw_sample_validates():
    s = RawSample(
        instruction="What are the terms of this agreement?",
        output="Payment due within 30 days.",
        domain=DatasetDomain.LEGAL,
    )
    assert s.domain == DatasetDomain.LEGAL
    assert s.input is None


def test_raw_sample_strips_whitespace():
    s = RawSample(
        instruction="  What is EBITDA?  ", output="  Earnings before interest.  "
    )
    assert s.instruction == "What is EBITDA?"
    assert s.output == "Earnings before interest."


def test_raw_sample_rejects_short_instruction():
    with pytest.raises(Exception):
        RawSample(instruction="short", output="Valid output text here")


def test_load_happy_path(sample_jsonl):
    samples = load_raw_dataset(sample_jsonl)
    assert len(samples) == 2


def test_load_skips_bad_records(bad_jsonl):
    samples = load_raw_dataset(bad_jsonl)
    assert len(samples) == 1
    assert samples[0].instruction == "Valid instruction text here"


def test_format_prompt_with_input():
    s = RawSample(
        instruction="What are the payment terms?",
        input="Net 30 from invoice date.",
        output="Payment is due within 30 days.",
    )
    prompt = format_prompt(s)
    assert "### Input:" in prompt
    assert s.input in prompt


def test_format_prompt_without_input():
    s = RawSample(
        instruction="Define force majeure in contract law.",
        output="Force majeure refers to unforeseeable circumstances.",
    )
    prompt = format_prompt(s)
    assert "### Input:" not in prompt
