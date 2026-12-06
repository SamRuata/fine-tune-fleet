"""Live Supabase round trip.

Everything else in the suite stubs the database, which is correct for
testing the service's logic and useless for testing that the schema
matches what the service writes. The three bugs that actually reached
production were all of this kind: a missing GRANT, a latency_ms column
declared integer while the service sends 523.57, and a NOT NULL on
served_by_experiment_id. A stubbed test catches none of them, because the
stub accepts anything.

Skips without credentials, so CI stays green with no secrets.
"""
from __future__ import annotations

import hashlib
import time

import pytest

from tests.conftest import requires_supabase

pytestmark = requires_supabase

MARKER = "pytest-roundtrip"


@pytest.fixture
def cleanup(live_client):
    """Remove anything this module wrote, pass or fail."""
    yield
    live_client.table("predictions").delete().eq(
        "environment", MARKER).execute()


@pytest.fixture
def experiment_id(live_client) -> int:
    """The experiments row a prediction must attribute itself to.

    predictions.served_by_experiment_id is NOT NULL by design: a prediction
    that cannot name the model which produced it is uninterpretable the
    moment a second model exists in the table. So every test here supplies
    a real id rather than None.
    """
    res = (live_client.table("experiments").select("id,name,macro_f1")
           .like("name", "finetune_best%")
           .order("created_at", desc=True).limit(1).execute())
    assert res.data, "no finetune_best row -- run src.finetune first"
    return int(res.data[0]["id"])


def test_prediction_round_trip_and_join(live_client, experiment_id, cleanup):
    """Write a prediction exactly as the service does, read it back, and
    confirm it joins to the experiments row that served it."""
    text = f"round trip at {time.time()}"
    row = {
        "request_hash": hashlib.sha256(text.encode()).hexdigest(),
        "fine_tuned_output": "spam",
        # A float on purpose: latency_ms being integer is a bug this
        # project actually shipped, and a round number would not catch it.
        "fine_tuned_confidence": 0.9982567429542542,
        "zero_shot_output": "ham",
        "zero_shot_confidence": 0.4258323240635247,
        "agree": False,
        "latency_ms": 523.57,
        "served_by_experiment_id": experiment_id,
        "n_chars": len(text),
        "environment": MARKER,
    }
    written = live_client.table("predictions").insert(row).execute()
    assert written.data, "insert returned no row"
    new_id = int(written.data[0]["id"])

    back = (live_client.table("predictions")
            .select("*, experiments(id,name,macro_f1)")
            .eq("id", new_id).single().execute())
    got = back.data

    assert got["request_hash"] == row["request_hash"]
    assert got["fine_tuned_output"] == "spam"
    assert got["zero_shot_output"] == "ham"
    assert got["agree"] is False
    assert float(got["latency_ms"]) == pytest.approx(523.57)
    assert got["n_chars"] == len(text)
    assert got["created_at"]

    joined = got.get("experiments")
    if isinstance(joined, list):
        joined = joined[0] if joined else None
    assert joined and int(joined["id"]) == experiment_id, \
        "prediction does not join to the experiment that served it"


def test_attribution_is_mandatory(live_client, cleanup):
    """A prediction with no experiment attached must be refused.

    This is the schema constraint being load-bearing rather than
    decorative: if the service ever loses track of which model is live,
    the insert fails loudly instead of quietly filing an orphan row.
    """
    from postgrest.exceptions import APIError

    with pytest.raises(APIError) as exc:
        live_client.table("predictions").insert({
            "request_hash": hashlib.sha256(b"orphan").hexdigest(),
            "fine_tuned_output": "ham",
            "fine_tuned_confidence": 0.9,
            "zero_shot_output": None,
            "zero_shot_confidence": None,
            "agree": None,
            "latency_ms": 10.0,
            "served_by_experiment_id": None,
            "n_chars": 6,
            "environment": MARKER,
        }).execute()

    assert "served_by_experiment_id" in str(exc.value)


def test_stored_row_contains_no_plaintext(live_client, experiment_id, cleanup):
    """The privacy invariant, verified against the real database.

    tests/test_privacy.py checks what the service hands to the client
    library. This checks what Postgres actually holds.
    """
    secret = "meeting at 7 at the Oakfield cafe, bring the folder"
    live_client.table("predictions").insert({
        "request_hash": hashlib.sha256(secret.encode()).hexdigest(),
        "fine_tuned_output": "ham",
        "fine_tuned_confidence": 0.98,
        "zero_shot_output": None,
        "zero_shot_confidence": None,
        "agree": None,
        "latency_ms": 41.3,
        "served_by_experiment_id": experiment_id,
        "n_chars": len(secret),
        "environment": MARKER,
    }).execute()

    rows = (live_client.table("predictions").select("*")
            .eq("environment", MARKER).execute()).data
    blob = " ".join(str(v) for r in rows for v in r.values()).lower()
    for word in ("oakfield", "folder", "meeting", "cafe"):
        assert word not in blob, f"{word!r} is stored in the database"


def test_documents_table_has_the_expected_splits(live_client):
    """Guards the corpus itself.

    A rerun of db/load.py that double-inserted, or a split that silently
    came back short because PostgREST capped the page at 1,000 rows, would
    change these counts.
    """
    counts = {}
    for split in ("train", "validation", "test"):
        res = (live_client.table("documents")
               .select("id", count="exact")
               .eq("split", split).limit(1).execute())
        counts[split] = res.count

    assert counts == {"train": 3611, "validation": 773, "test": 776}, counts


def test_experiments_contains_both_arms_of_the_comparison(live_client):
    """The leaderboard must hold the baseline as well as the fine-tuned
    runs -- the rubric requires the zero-shot baseline to exist as an
    experiments row, not just as a number in the README."""
    res = (live_client.table("experiments")
           .select("name,base_model,macro_f1").execute())
    rows = res.data or []

    zero_shot = [r for r in rows if r["base_model"] == "zero_shot"]
    finetuned = [r for r in rows if r["base_model"] != "zero_shot"]

    assert zero_shot, "no zero_shot baseline row in experiments"
    assert len(finetuned) >= 3, "fewer than three fine-tuning runs recorded"
    assert max(r["macro_f1"] for r in finetuned) > \
        max(r["macro_f1"] for r in zero_shot)