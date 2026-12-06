"""Metrics, and a bootstrap confidence interval on the headline number.

Macro-F1 is the headline, not accuracy. The corpus is 12.4% spam, so a model
that answers "ham" to everything scores 87.6% accurate and catches nothing.
Macro-F1 averages the two classes' F1 equally, so the rare class counts as
much as the common one, and that degenerate model scores 0.47.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

CLASS_NAMES = ["ham", "spam"]


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> List[List[int]]:
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm.tolist()


def per_class(y_true: np.ndarray, y_pred: np.ndarray) -> List[Dict]:
    out = []
    for c in (0, 1):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out.append({
            "label": c, "class_name": CLASS_NAMES[c],
            "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "support": int((y_true == c).sum()),
        })
    return out


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean([c["f1"] for c in per_class(y_true, y_pred)]))


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def summarize(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = per_class(y_true, y_pred)
    spam = classes[1]
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(np.mean([c["f1"] for c in classes])),
        "spam_precision": spam["precision"],
        "spam_recall": spam["recall"],
        "per_class": classes,
        "confusion": confusion(y_true, y_pred),
        "n": int(len(y_true)),
    }


def bootstrap_ci(y_true: Sequence[int], y_pred: Sequence[int],
                 n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 42) -> Tuple[float, float]:
    """95% percentile bootstrap CI on macro-F1.

    Resamples the *test set* with replacement and recomputes the metric each
    time. This answers the question the leaderboard needs answered: how much
    of the gap between two models is the models, and how much is which 776
    messages happened to land in the test split. A Δ smaller than the width
    of these intervals is not a result.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        scores[b] = macro_f1(y_true[idx], y_pred[idx])

    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_delta(y_true: Sequence[int], y_a: Sequence[int],
                           y_b: Sequence[int], n_boot: int = 2000,
                           alpha: float = 0.05, seed: int = 42) -> Dict:
    """CI on the DIFFERENCE between two models, resampling them together.

    Paired, deliberately. Both models are scored on the same resampled rows,
    so the shared difficulty of those rows cancels and what is left is the
    gap between the models. Two independent intervals that happen to overlap
    do not tell you the difference is insignificant; this does.
    """
    y_true = np.asarray(y_true)
    y_a, y_b = np.asarray(y_a), np.asarray(y_b)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = macro_f1(y_true[idx], y_a[idx]) - macro_f1(y_true[idx], y_b[idx])

    lo, hi = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "delta": macro_f1(y_true, y_a) - macro_f1(y_true, y_b),
        "ci_low": float(lo), "ci_high": float(hi),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }