"""The metric implementations, checked against cases computed by hand.

shared/metrics.py is hand-written rather than imported from sklearn, so it
needs its own tests -- every number in the README passes through it.
"""
from __future__ import annotations

import pytest

from shared.metrics import (accuracy, bootstrap_ci, confusion, macro_f1,
                            paired_bootstrap_delta, summarize)


def test_perfect_prediction():
    y = [0, 1, 0, 1]
    assert macro_f1(y, y) == pytest.approx(1.0)
    assert accuracy(y, y) == pytest.approx(1.0)


def test_confusion_orientation():
    """Rows are truth, columns are prediction. Getting this backwards
    silently swaps precision and recall everywhere."""
    cm = confusion([0, 0, 1, 1], [0, 1, 0, 1])
    assert cm == [[1, 1], [1, 1]]

    cm = confusion([0, 0, 0, 1], [0, 0, 0, 0])   # one missed spam
    assert cm == [[3, 0], [1, 0]]


def test_macro_f1_punishes_the_degenerate_model():
    """On a 90/10 split, always-ham is 90% accurate and must not look good."""
    y = [0] * 90 + [1] * 10
    always_ham = [0] * 100
    assert accuracy(y, always_ham) == pytest.approx(0.90)
    assert macro_f1(y, always_ham) < 0.50


def test_summarize_precision_and_recall_are_not_swapped():
    #  true spam = 2, predicted spam = 4, correct = 2
    y_true = [1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 1, 0, 0]
    s = summarize(y_true, y_pred)
    assert s["spam_precision"] == pytest.approx(0.5)   # 2 of 4 flagged
    assert s["spam_recall"] == pytest.approx(1.0)      # 2 of 2 caught


def test_bootstrap_is_deterministic_under_a_seed():
    y = [0, 1] * 50
    p = [0, 1] * 40 + [1, 0] * 10
    assert bootstrap_ci(y, p, n_boot=200) == bootstrap_ci(y, p, n_boot=200)


def test_bootstrap_interval_brackets_the_point_estimate():
    y = [0] * 80 + [1] * 20
    p = [0] * 75 + [1] * 5 + [1] * 18 + [0] * 2
    lo, hi = bootstrap_ci(y, p, n_boot=500)
    assert lo <= macro_f1(y, p) <= hi


def test_paired_bootstrap_detects_a_real_difference():
    y = [0] * 50 + [1] * 50
    good = list(y)
    bad = [0] * 100                      # never predicts spam
    d = paired_bootstrap_delta(y, good, bad, n_boot=500)
    assert d["delta"] > 0 and d["excludes_zero"]


def test_paired_bootstrap_finds_no_difference_between_identical_models():
    y = [0, 1] * 50
    p = [0, 1] * 45 + [1, 0] * 5
    d = paired_bootstrap_delta(y, p, p, n_boot=500)
    assert d["delta"] == pytest.approx(0.0)
    assert not d["excludes_zero"]