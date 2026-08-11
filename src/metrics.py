#!/usr/bin/env python3
"""Evaluation metrics for the SCORE benchmark.

Implements Exact Match (EM), F1, and Jaccard similarity for both
single-choice and multi-choice questions. Predictions and gold
answers are treated as sets of option letters (A, B, C, ...).
"""

from typing import Iterable, Set
import re


_OPTION_RE = re.compile(r"\b([A-Z])\b")


def _normalize_letters(text: str) -> Set[str]:
    """Extract uppercase option letters from a free-form model response."""
    if not text:
        return set()
    cleaned = text.strip().upper()
    return set(_OPTION_RE.findall(cleaned))


def exact_match(prediction: str, gold: Iterable[str]) -> int:
    """1 if the predicted letter set exactly matches the gold set, else 0."""
    pred_set = _normalize_letters(prediction)
    gold_set = {g.upper() for g in gold}
    return 1 if pred_set == gold_set else 0


def f1_score(prediction: str, gold: Iterable[str]) -> float:
    """Set-based F1 between predicted and gold option-letter sets."""
    pred_set = _normalize_letters(prediction)
    gold_set = {g.upper() for g in gold}
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def jaccard(prediction: str, gold: Iterable[str]) -> float:
    """Jaccard similarity between predicted and gold option-letter sets."""
    pred_set = _normalize_letters(prediction)
    gold_set = {g.upper() for g in gold}
    if not pred_set and not gold_set:
        return 1.0
    union = pred_set | gold_set
    if not union:
        return 0.0
    return len(pred_set & gold_set) / len(union)


def aggregate_per_cell(records):
    """Aggregate raw (model, tier, style, dataset, em, f1) records into
    a per-(model, tier, style) summary table.

    Returns: dict keyed by (model, tier, style) -> {"em": float, "f1": float, "n": int}
    """
    summary = {}
    for r in records:
        key = (r["model"], r["tier"], r["style"])
        cell = summary.setdefault(key, {"em_sum": 0.0, "f1_sum": 0.0, "n": 0})
        cell["em_sum"] += r["em"]
        cell["f1_sum"] += r["f1"]
        cell["n"] += 1
    return {
        k: {"em": v["em_sum"] / v["n"], "f1": v["f1_sum"] / v["n"], "n": v["n"]}
        for k, v in summary.items()
    }


if __name__ == "__main__":
    pred = "The correct answer is A and D"
    gold = ["A", "D"]
    print(f"EM={exact_match(pred, gold)}, F1={f1_score(pred, gold):.3f}, Jaccard={jaccard(pred, gold):.3f}")