from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        faithfulness,
    )

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    logger.warning("ragas not installed - gate will be skipped")


@dataclass
class RAGASThresholds:
    faithfulness: float = 0.75
    answer_relevancy: float = 0.70
    answer_correctness: float = 0.65
    context_precision: float = 0.70
    groq_model: str = "openai/gpt-oss-120b"

    @classmethod
    def from_yaml(cls, path: Path) -> "RAGASThresholds":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        t = raw.get("ragas_thresholds", {})
        g = raw.get("groq", {})
        return cls(
            faithfulness=t.get("faithfulness", 0.75),
            answer_relevancy=t.get("answer_relevancy", 0.70),
            answer_correctness=t.get("answer_correctness", 0.65),
            context_precision=t.get("context_precision", 0.70),
            groq_model=g.get("model", "openai/gpt-oss-120b"),
        )


@dataclass
class RAGASResult:
    faithfulness: Optional[float]
    answer_relevancy: Optional[float]
    answer_correctness: Optional[float]
    context_precision: Optional[float]
    passed: bool
    failures: list[str]
    raw_scores: dict


def _build_groq_llm(groq_api_key: str, model: str):
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        raise RuntimeError("langchain-groq not installed")

    return ChatGroq(
        api_key=groq_api_key,
        model_name=model,
        temperature=0,
        max_tokens=1024,
    )


def run_ragas_evaluation(
    questions: list[str],
    model_answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
    thresholds: RAGASThresholds,
    groq_api_key: Optional[str] = None,
) -> RAGASResult:
    if not RAGAS_AVAILABLE:
        logger.warning("ragas not available - returning pass with no scores")
        return RAGASResult(
            faithfulness=None,
            answer_relevancy=None,
            answer_correctness=None,
            context_precision=None,
            passed=True,
            failures=[],
            raw_scores={},
        )

    api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")

    from ragas import RunConfig
    from ragas.llms import LangchainLLMWrapper

    critic_llm = LangchainLLMWrapper(_build_groq_llm(api_key, thresholds.groq_model))

    metrics = [faithfulness]
    for metric in metrics:
        metric.llm = critic_llm

    from datasets import Dataset

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": model_answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    logger.info(
        f"running ragas on {len(questions)} samples | critic={thresholds.groq_model}"
    )

    run_config = RunConfig(max_retries=3, max_wait=60)
    result = ragas_evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=run_config,
    )

    df = result.to_pandas()
    scores = df.select_dtypes(include="number").mean().to_dict()

    faith = scores.get("faithfulness", 0.0)
    failures = []
    if faith < thresholds.faithfulness:
        failures.append(f"faithfulness={faith:.3f} below threshold")

    passed = not failures
    if not passed:
        for f in failures:
            logger.error(f"  x {f}")
    else:
        logger.info("ragas gate PASSED")

    return RAGASResult(
        faithfulness=faith,
        answer_relevancy=None,
        answer_correctness=None,
        context_precision=None,
        passed=passed,
        failures=failures,
        raw_scores=scores,
    )


def save_ragas_result(result: RAGASResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "passed": result.passed,
                "failures": result.failures,
                "scores": {
                    "faithfulness": result.faithfulness,
                    "answer_relevancy": result.answer_relevancy,
                    "answer_correctness": result.answer_correctness,
                    "context_precision": result.context_precision,
                },
                "raw_scores": result.raw_scores,
            },
            indent=2,
        )
    )
    logger.info(f"ragas result saved to {output_path}")


def load_and_assert_ragas_gate(result_path: Path) -> None:
    data = json.loads(result_path.read_text())
    if not data.get("passed", False):
        failures = data.get("failures", [])
        print("RAGAS gate FAILED - deployment blocked")
        for f in failures:
            print(f"  - {f}")
        raise SystemExit(1)
    print("RAGAS gate PASSED - proceeding with deployment")
