from __future__ import annotations

import pytest

from evaluation.metrics import compute_domain_f1, compute_rouge
from evaluation.ragas_gate import RAGASResult, RAGASThresholds


def test_rouge_perfect_match():
    preds = ["The contract specifies payment within thirty days."]
    refs = ["The contract specifies payment within thirty days."]
    scores = compute_rouge(preds, refs)
    assert scores["rouge1_f"] == pytest.approx(1.0, abs=0.01)


def test_rouge_no_overlap():
    preds = ["Completely unrelated text about basketball."]
    refs = ["Legal indemnification clause with specific obligations."]
    scores = compute_rouge(preds, refs)
    assert scores["rouge1_f"] < 0.1


def test_domain_f1_perfect():
    kw = ["plaintiff", "defendant", "liability"]
    preds = ["The plaintiff and defendant share liability."]
    refs = ["The plaintiff and defendant share liability."]
    scores = compute_domain_f1(preds, refs, kw)
    assert scores["domain_f1"] == pytest.approx(1.0, abs=0.01)


def test_domain_f1_pred_misses_keywords():
    kw = ["EBITDA", "leverage", "covenant"]
    preds = ["The company performed well this quarter."]
    refs = ["EBITDA improved while maintaining leverage and covenant compliance."]
    scores = compute_domain_f1(preds, refs, kw)
    assert scores["domain_f1"] == pytest.approx(0.0, abs=0.01)


def test_ragas_thresholds_defaults():
    t = RAGASThresholds()
    assert t.faithfulness == 0.75
    assert t.answer_relevancy == 0.70


def test_ragas_result_pass():
    r = RAGASResult(
        faithfulness=0.85,
        answer_relevancy=0.80,
        answer_correctness=0.75,
        context_precision=0.78,
        passed=True,
        failures=[],
        raw_scores={},
    )
    assert r.passed is True


def test_ragas_result_fail():
    r = RAGASResult(
        faithfulness=0.60,
        answer_relevancy=0.80,
        answer_correctness=0.75,
        context_precision=0.78,
        passed=False,
        failures=["faithfulness=0.600 < 0.75"],
        raw_scores={},
    )
    assert not r.passed
    assert len(r.failures) == 1


def test_ragas_gate_save_and_load(tmp_path):
    import json

    from evaluation.ragas_gate import load_and_assert_ragas_gate, save_ragas_result

    r = RAGASResult(
        faithfulness=0.85,
        answer_relevancy=0.80,
        answer_correctness=0.75,
        context_precision=0.78,
        passed=True,
        failures=[],
        raw_scores={},
    )
    p = tmp_path / "result.json"
    save_ragas_result(r, p)
    assert json.loads(p.read_text())["passed"] is True
    load_and_assert_ragas_gate(p)


def test_ragas_gate_exits_on_failure(tmp_path):
    from evaluation.ragas_gate import load_and_assert_ragas_gate, save_ragas_result

    r = RAGASResult(
        faithfulness=0.50,
        answer_relevancy=0.80,
        answer_correctness=0.75,
        context_precision=0.78,
        passed=False,
        failures=["faithfulness=0.500 < 0.75"],
        raw_scores={},
    )
    p = tmp_path / "result.json"
    save_ragas_result(r, p)
    with pytest.raises(SystemExit) as exc:
        load_and_assert_ragas_gate(p)
    assert exc.value.code == 1
