from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    from trulens_eval import Feedback, Tru, TruBasicApp
    from trulens_eval.feedback.provider import OpenAI as TruOpenAI

    TRULENS_AVAILABLE = True
except ImportError:
    TRULENS_AVAILABLE = False
    logger.warning("trulens-eval not installed — logging will be skipped")


@dataclass
class TruLensConfig:
    app_id: str = "coldforge-mistral7b"
    database_url: Optional[str] = None
    openai_model: str = "gpt-4o-mini"


class TruLensLogger:
    def __init__(self, config: TruLensConfig | None = None) -> None:
        self._config = config or TruLensConfig()
        self._tru: Optional[Any] = None
        self._feedbacks: list[Any] = []

    def initialize(self) -> None:
        if not TRULENS_AVAILABLE:
            logger.warning("trulens not available — skipping initialization")
            return
        if not os.environ.get("OPENAI_API_KEY"):
            logger.warning("OPENAI_API_KEY not set — trulens feedback skipped")
            return

        self._tru = Tru(database_url=self._config.database_url)
        provider = TruOpenAI(model_engine=self._config.openai_model)

        self._feedbacks = [
            Feedback(provider.relevance, name="Answer Relevance").on_input_output(),
            Feedback(provider.coherence, name="Coherence").on_output(),
            Feedback(provider.harmlessness, name="Harmlessness").on_output(),
        ]
        logger.info(f"trulens initialized | app_id={self._config.app_id}")

    def log_single(self, question: str, answer: str) -> None:
        if not TRULENS_AVAILABLE or self._tru is None:
            return
        try:
            with TruBasicApp(
                lambda q: answer,
                app_id=self._config.app_id,
                feedbacks=self._feedbacks,
            ) as recording:
                recording.app(question)
        except Exception as e:
            logger.warning(f"trulens log_single failed: {e}")

    def print_leaderboard(self) -> None:
        if not TRULENS_AVAILABLE or self._tru is None:
            return
        try:
            df = self._tru.get_leaderboard(app_ids=[self._config.app_id])
            logger.info(f"trulens leaderboard:\n{df.to_string()}")
        except Exception as e:
            logger.warning(f"failed to fetch leaderboard: {e}")

    def launch_dashboard(self, port: int = 8501) -> None:
        if not TRULENS_AVAILABLE or self._tru is None:
            logger.warning("trulens not available")
            return
        self._tru.run_dashboard(port=port)
