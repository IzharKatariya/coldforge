from __future__ import annotations

import math

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_rouge(
    predictions: list[str],
    references: list[str],
) -> dict[str, float]:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        raise RuntimeError("pip install rouge-score")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []

    for pred, ref in zip(predictions, references):
        s = scorer.score(ref, pred)
        r1.append(s["rouge1"].fmeasure)
        r2.append(s["rouge2"].fmeasure)
        rl.append(s["rougeL"].fmeasure)

    return {
        "rouge1_f": sum(r1) / len(r1),
        "rouge2_f": sum(r2) / len(r2),
        "rougeL_f": sum(rl) / len(rl),
    }


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
) -> dict[str, float]:
    try:
        from bert_score import score as bert_score
    except ImportError:
        raise RuntimeError("pip install bert-score")

    P, R, F = bert_score(
        predictions,
        references,
        model_type=model_type,
        lang="en",
        verbose=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    return {
        "bertscore_precision": P.mean().item(),
        "bertscore_recall": R.mean().item(),
        "bertscore_f1": F.mean().item(),
    }


def compute_perplexity(
    texts: list[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024,
    stride: int = 512,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    all_nlls: list[float] = []
    all_counts: list[int] = []

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt")
            input_ids = enc.input_ids.to(device)
            seq_len = input_ids.shape[1]
            prev_end = 0

            for begin in range(0, seq_len, stride):
                end = min(begin + max_length, seq_len)
                trg_len = end - prev_end
                chunk = input_ids[:, begin:end]
                labels = chunk.clone()
                labels[:, :-trg_len] = -100

                loss = model(chunk, labels=labels).loss.item()
                all_nlls.append(loss * trg_len)
                all_counts.append(trg_len)
                prev_end = end

                if end == seq_len:
                    break

    return math.exp(sum(all_nlls) / sum(all_counts))


def compute_domain_f1(
    predictions: list[str],
    references: list[str],
    domain_keywords: list[str],
) -> dict[str, float]:
    keyword_set = {kw.lower() for kw in domain_keywords}
    precisions, recalls, f1s = [], [], []

    for pred, ref in zip(predictions, references):
        pred_kw = set(pred.lower().split()) & keyword_set
        ref_kw = set(ref.lower().split()) & keyword_set

        if not pred_kw and not ref_kw:
            precisions.append(1.0)
            recalls.append(1.0)
            f1s.append(1.0)
            continue

        tp = len(pred_kw & ref_kw)
        prec = tp / len(pred_kw) if pred_kw else 0.0
        rec = tp / len(ref_kw) if ref_kw else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "domain_precision": sum(precisions) / len(precisions),
        "domain_recall": sum(recalls) / len(recalls),
        "domain_f1": sum(f1s) / len(f1s),
    }


LEGAL_KEYWORDS = [
    "plaintiff",
    "defendant",
    "jurisdiction",
    "statute",
    "liability",
    "indemnification",
    "arbitration",
    "covenant",
    "breach",
    "remedy",
    "injunction",
    "damages",
    "negligence",
    "fiduciary",
    "tort",
]

FINANCIAL_KEYWORDS = [
    "EBITDA",
    "amortization",
    "depreciation",
    "equity",
    "leverage",
    "covenant",
    "collateral",
    "liquidity",
    "derivative",
    "hedge",
    "margin",
    "yield",
    "maturity",
    "tranche",
    "coupon",
]
