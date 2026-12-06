"""Regression tests on the measured results.

These assert against the artifacts the pipeline produced, so a future change
that quietly degrades the model -- or a rerun that silently reintroduces
leakage -- fails the build instead of reaching the README.

Thresholds are set below the observed values with room to spare. They are
guardrails, not restatements of the numbers.
"""
from __future__ import annotations


def test_fine_tuning_beats_the_zero_shot_baseline(finetuned_artifact,
                                                  baseline_artifact):
    ft = finetuned_artifact["metrics"]["macro_f1"]
    zs = baseline_artifact["metrics"]["macro_f1"]
    assert ft > zs, f"fine-tuned {ft:.4f} did not beat baseline {zs:.4f}"
    assert ft - zs > 0.15, "the advantage collapsed; investigate before shipping"


def test_the_advantage_is_statistically_distinguishable(finetuned_artifact,
                                                        baseline_artifact):
    """A gap without an interval is an anecdote.

    Recomputed here with a paired bootstrap rather than trusting the number
    printed at training time.
    """
    from shared.metrics import paired_bootstrap_delta

    y_true = finetuned_artifact["y_true"]
    assert y_true == baseline_artifact["y_true"], \
        "artifacts are not row-aligned; the paired test would be meaningless"

    d = paired_bootstrap_delta(y_true, finetuned_artifact["y_pred"],
                               baseline_artifact["y_pred"])
    assert d["delta"] > 0
    assert d["excludes_zero"], "95% CI on the difference includes zero"


def test_baseline_clears_the_majority_class_floor(baseline_artifact):
    """A baseline that loses to 'always predict ham' is a straw man, and
    beating it would prove nothing."""
    from shared.metrics import macro_f1

    y = baseline_artifact["y_true"]
    floor = macro_f1(y, [0] * len(y))
    assert baseline_artifact["metrics"]["macro_f1"] > floor


def test_model_is_useful_in_absolute_terms(finetuned_artifact):
    m = finetuned_artifact["metrics"]
    assert m["macro_f1"] > 0.90
    assert m["spam_precision"] > 0.85, "too many false alarms to be usable"
    assert m["spam_recall"] > 0.85, "missing too much spam to be usable"


def test_confidence_interval_is_reported_and_sane(finetuned_artifact):
    lo, hi = finetuned_artifact["ci"]
    assert lo < finetuned_artifact["metrics"]["macro_f1"] < hi
    assert hi - lo < 0.10, "interval this wide means the test set is too small"


def test_threshold_was_selected_not_assumed(finetuned_artifact,
                                            baseline_artifact):
    for art in (finetuned_artifact, baseline_artifact):
        assert 0.0 < art["threshold"] < 1.0


def test_quantization_cost_nothing_measurable(quantization_artifact):
    """The deployment depends on int8. If a future torch version makes
    quantization lossy, this fails before anything ships."""
    q = quantization_artifact
    assert q["int8"]["mb"] < q["fp32"]["mb"]
    assert abs(q["paired_delta"]["delta"]) < 0.02
    assert not q["paired_delta"]["excludes_zero"], \
        "quantization now has a measurable accuracy cost"


def test_the_sweep_actually_swept(finetuned_artifact):
    """The brief requires at least three configurations, genuinely varied."""
    sweep = finetuned_artifact["sweep"]
    assert len(sweep) >= 3
    assert len({(r["lr"], r["batch_size"], r["epochs"], r["weighted"])
                for r in sweep}) == len(sweep)