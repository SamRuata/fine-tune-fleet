"""Service contract: schemas, validation, the one-slot registry, degradation."""
from __future__ import annotations

import pytest


def test_healthz_is_cheap_and_truthful(api):
    client, _m, _db = api
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    # A health check must not load a model -- Render polls this during a
    # cold start and it has to answer in milliseconds.
    assert body["fine_tuned_loaded"] is False
    assert body["resident_model"] is None
    assert "uptime_seconds" in body


def test_predict_schema(api):
    client, _m, _db = api
    body = client.post("/predict",
                       json={"text": "WINNER! claim your free prize"}).json()

    for key in ("label", "label_id", "spam_probability", "confidence",
                "threshold", "model", "quantized", "latency_ms", "load_ms",
                "cold_start", "swapped", "environment"):
        assert key in body, f"missing {key}"

    assert body["label"] in ("ham", "spam")
    assert 0.0 <= body["spam_probability"] <= 1.0
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["label_id"] == int(body["spam_probability"] >= body["threshold"])


def test_cold_start_is_reported_once(api):
    """load_ms and latency_ms must not be conflated.

    The first call pays for acquiring the model; the second does not. A
    service reporting a 28-second download as inference latency is lying
    about how fast it is.
    """
    client, _m, _db = api
    first = client.post("/predict", json={"text": "hi"}).json()
    second = client.post("/predict", json={"text": "hi"}).json()

    assert first["cold_start"] is True and first["load_ms"] > 0
    assert second["cold_start"] is False and second["load_ms"] == 0
    assert second["latency_ms"] < first["load_ms"]
    assert first["swapped"] is False      # nothing to evict on the first call


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_text_rejected(api, text):
    client, _m, _db = api
    assert client.post("/predict", json={"text": text}).status_code == 422


def test_oversized_text_rejected(api):
    client, m, _db = api
    r = client.post("/predict", json={"text": "a" * (m.MAX_CHARS + 1)})
    assert r.status_code == 422
    assert str(m.MAX_CHARS) in r.json()["detail"]


def test_zero_shot_disabled_explains_itself(api):
    """A 503 that names the switch and points somewhere useful is part of
    the deliverable, not an error path nobody reads."""
    client, _m, _db = api
    r = client.post("/predict_zero_shot", json={"text": "hello"})
    assert r.status_code == 503
    detail = r.json()["detail"].lower()
    assert "enable_zero_shot" in detail and "/experiments" in detail


def test_zero_shot_returns_a_baseline_answer(api, monkeypatch):
    client, m, db = api
    monkeypatch.setattr(m, "ENABLE_ZERO_SHOT", True)

    body = client.post("/predict_zero_shot",
                       json={"text": "claim your free prize"}).json()
    assert body["label"] in ("ham", "spam")
    assert body["model"] == m.ZERO_SHOT_MODEL
    assert db.written[-1]["zero_shot_output"] == body["label"]


def test_comparison_is_free_when_the_other_model_is_resident(api, monkeypatch):
    """The fine-tuned model is scored BEFORE the swap evicts it.

    That ordering is the whole reason `agree` can be recorded at all on a
    one-slot box: scoring it afterwards would cost a second swap.
    """
    client, m, db = api
    monkeypatch.setattr(m, "ENABLE_ZERO_SHOT", True)

    client.post("/predict", json={"text": "warm the fine-tuned model"})
    body = client.post("/predict_zero_shot",
                       json={"text": "claim your free prize"}).json()

    assert body["fine_tuned_label"] in ("ham", "spam")
    assert body["agree"] in (True, False)
    assert db.written[-1]["agree"] is body["agree"]


def test_registry_holds_exactly_one_model(api, monkeypatch):
    """The invariant the 512 MB deployment depends on."""
    client, m, _db = api
    monkeypatch.setattr(m, "ENABLE_ZERO_SHOT", True)

    client.post("/predict", json={"text": "one"})
    assert m.FT.ready() and not m.ZS.ready()

    body = client.post("/predict_zero_shot", json={"text": "two"}).json()
    assert m.ZS.ready() and not m.FT.ready(), "both models were resident"
    assert body["swapped"] is True
    assert body["load_ms"] > 0

    client.post("/predict", json={"text": "three"})
    assert m.FT.ready() and not m.ZS.ready()
    assert m.REGISTRY.swaps == 2


def test_database_outage_does_not_fail_the_prediction(api, monkeypatch):
    """Logging is best-effort. Supabase being down degrades the record, not
    the service -- and the failure is counted rather than swallowed."""
    client, m, _db = api

    def boom():
        raise RuntimeError("supabase unreachable")

    monkeypatch.setattr(m, "supabase", boom)

    r = client.post("/predict", json={"text": "still works"})
    assert r.status_code == 200
    assert r.json()["label"] in ("ham", "spam")
    assert m.METRICS["log_failures"] == 1


def test_metrics_counts_and_percentiles(api):
    client, m, _db = api
    for i in range(5):
        client.post("/predict", json={"text": f"message {i}"})

    body = client.get("/metrics").json()
    assert body["predict"] == 5
    assert body["latency_ms"]["n"] == 5
    assert body["latency_ms"]["p95"] >= body["latency_ms"]["p50"]
    assert body["errors"] == 0
    assert body["model_swaps"] == 0


def test_version_reports_what_is_actually_served(api):
    client, m, _db = api
    client.post("/predict", json={"text": "warm"})
    body = client.get("/version").json()
    assert body["model_repo"] == m.MODEL_REPO_ID
    assert body["one_slot_registry"] is True
    assert body["resident_model"] == "finetuned"
    assert body["served_by_experiment_id"] == 7
    assert body["environment"] == m.ENVIRONMENT


def test_experiments_endpoint_shape(api):
    client, _m, _db = api
    body = client.get("/experiments").json()
    assert "experiments" in body and body["count"] == len(body["experiments"])