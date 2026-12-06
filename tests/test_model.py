"""Smoke test against the real published model.

Skipped by default: it downloads 268 MB. Run it before a deploy with
    $env:RUN_MODEL_TESTS="1"; pytest tests/test_model.py -q
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="set RUN_MODEL_TESTS=1 to download and exercise the real model")

SPAM = ("WINNER!! You have been selected to receive a 900 prize reward! "
        "Call 09061701461 now to claim.")
HAM = "running late, grab me a coffee?"


def test_real_model_classifies_an_obvious_pair():
    from api.main import FT

    FT.load()
    assert FT.predict(SPAM)["label"] == "spam"
    assert FT.predict(HAM)["label"] == "ham"


def test_serving_threshold_came_from_the_hub():
    """If serving.json goes missing the service silently falls back to 0.5.
    That is survivable but it is not what was selected, so it should be
    caught before a deploy rather than after."""
    from api.main import FT

    FT.load()
    assert FT.threshold != 0.5, "serving.json was not found on the Hub"
    assert 0.0 < FT.threshold < 1.0