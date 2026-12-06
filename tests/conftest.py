"""Shared fixtures.

The API tests never load real weights. A 139 MB download inside CI would
make the suite slow enough that nobody runs it, and a test that nobody runs
is worse than no test. The models are stubbed; what is under test here is
the service's contract -- validation, error handling, privacy, the one-slot
registry, degradation -- not DistilBERT's arithmetic, which src.finetune
already measured.

The fakes implement the same holder interface the registry drives:
kind / ready() / load() / unload() / predict(). When that interface changes,
these break, which is the point.

The real model is exercised by tests/test_model.py, which skips unless
RUN_MODEL_TESTS=1 is set. Tests needing a live database skip unless
credentials are present, so the suite is green on a fresh clone.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import pytest

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def has_supabase_creds() -> bool:
    """True when a live round trip is possible.

    CI has no secrets by design, so anything touching the real database
    skips there rather than failing. Reads .env if python-dotenv is
    installed, so a local run picks up credentials without exporting them.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    return bool(os.environ.get("SUPABASE_URL")
                and os.environ.get("SUPABASE_SERVICE_KEY"))


requires_supabase = pytest.mark.skipif(
    not has_supabase_creds(),
    reason="SUPABASE_URL / SUPABASE_SERVICE_KEY not set")


class FakeModel:
    """Stands in for a model holder.

    Classifies by a keyword rule so tests can assert on specific outputs
    without weights. Mirrors the real holder interface exactly, including
    unload(), so the one-slot registry can evict it.
    """

    kind = "fake"

    def __init__(self, threshold: float = 0.17) -> None:
        self.threshold = threshold
        self.max_length = 64
        self.quantized = True
        self.load_ms = 0.0
        self.source = f"fake:{self.kind}"
        self.fallback_reason = None
        self.loaded = False
        self.loads = 0
        self.unloads = 0

    def ready(self) -> bool:
        return self.loaded

    def load(self) -> float:
        if self.loaded:
            return 0.0
        self.loaded = True
        self.loads += 1
        self.load_ms = 1234.0
        return self.load_ms

    def unload(self) -> None:
        self.loaded = False
        self.unloads += 1

    def predict(self, text: str) -> Dict:
        spam_prob = 0.98 if any(
            w in text.lower() for w in ("winner", "prize", "claim", "free")
        ) else 0.02
        label = int(spam_prob >= self.threshold)
        return {
            "label": ["ham", "spam"][label],
            "label_id": label,
            "spam_probability": spam_prob,
            "confidence": spam_prob if label else 1.0 - spam_prob,
        }


class FakeFineTuned(FakeModel):
    kind = "finetuned"

    def __init__(self) -> None:
        super().__init__(threshold=0.17)


class FakeZeroShot(FakeModel):
    kind = "zero_shot"

    def __init__(self) -> None:
        super().__init__(threshold=0.70)
        self.template = "The purpose of this text message is {}."
        self.labels = ["to talk to someone the sender knows",
                       "to advertise a prize, product, or paid service"]


class RecordingTable:
    def __init__(self, sink: List[Dict], rows: List[Dict]):
        self._sink, self._rows = sink, rows

    def insert(self, row):
        self._sink.append(row)
        return self

    def select(self, *_a, **_k):
        return self

    def order(self, *_a, **_k):
        return self

    def like(self, *_a, **_k):
        return self

    def eq(self, *_a, **_k):
        return self

    def limit(self, *_a, **_k):
        return self

    def range(self, *_a, **_k):
        return self

    def execute(self):
        return type("Res", (), {"data": self._rows})()


class RecordingClient:
    """Captures every row the service tries to write.

    The privacy test reads this: whatever ends up here is exactly what
    would have reached the database.
    """

    def __init__(self, rows: List[Dict] | None = None):
        self.written: List[Dict] = []
        self._rows = rows or [{"id": 7, "name": "finetune_best_lr3e5_bs16_e3"}]

    def table(self, _name: str):
        return RecordingTable(self.written, self._rows)


@pytest.fixture
def api(monkeypatch):
    """A TestClient with both models stubbed, a fresh registry, and the
    database recorded. Returns (client, module, db)."""
    from fastapi.testclient import TestClient

    import api.main as m

    monkeypatch.setattr(m, "FT", FakeFineTuned())
    monkeypatch.setattr(m, "ZS", FakeZeroShot())
    monkeypatch.setattr(m, "REGISTRY", m.Registry())
    monkeypatch.setattr(m, "_served_by", None)
    monkeypatch.setattr(m, "LOG_PREDICTIONS", True)
    monkeypatch.setattr(m, "ENABLE_ZERO_SHOT", False)

    client = RecordingClient()
    monkeypatch.setattr(m, "supabase", lambda: client)

    m.METRICS.update({"requests": 0, "predict": 0, "predict_zero_shot": 0,
                      "errors": 0, "log_failures": 0, "latencies_ms": []})

    yield TestClient(m.app), m, client


@pytest.fixture
def live_client():
    """A real Supabase client, for the round-trip test only."""
    if not has_supabase_creds():
        pytest.skip("no Supabase credentials")
    from supabase import create_client

    return create_client(os.environ["SUPABASE_URL"],
                         os.environ["SUPABASE_SERVICE_KEY"])


def _load(name: str):
    path = ARTIFACTS / name
    if not path.exists():
        pytest.skip(f"{path} missing -- run the pipeline first")
    return json.loads(path.read_text())


@pytest.fixture
def baseline_artifact():
    return _load("baseline_test_preds.json")


@pytest.fixture
def finetuned_artifact():
    return _load("finetuned_test_preds.json")


@pytest.fixture
def quantization_artifact():
    return _load("quantization.json")