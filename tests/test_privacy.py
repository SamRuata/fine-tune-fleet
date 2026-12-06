"""The privacy invariant, enforced rather than promised.

The README claims no submitted message text is stored. A claim in a README
is worth nothing; this file is what makes it true, by inspecting exactly
what the service hands to the database.
"""
from __future__ import annotations

import hashlib
import re

SECRET = "my bank PIN is 4417 and my address is 12 Oakfield Road"


def test_hash_is_sha256_hex():
    from api.main import sha256

    h = sha256(SECRET)
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert h == hashlib.sha256(SECRET.encode("utf-8")).hexdigest()


def test_hash_is_stable_and_distinct():
    from api.main import sha256

    assert sha256(SECRET) == sha256(SECRET)
    assert sha256(SECRET) != sha256(SECRET + ".")


def test_no_raw_text_reaches_the_database(api):
    """The load-bearing test of the whole privacy section.

    Every value written is searched for the submitted text and for any
    distinctive word in it. A future change that adds a convenient
    `"text": text` field to the log payload fails here.
    """
    client, m, db = api
    r = client.post("/predict", json={"text": SECRET})
    assert r.status_code == 200
    assert db.written, "nothing was logged; the test would pass vacuously"

    row = db.written[0]
    blob = " ".join(str(v) for v in row.values()).lower()
    assert SECRET.lower() not in blob
    for word in ("bank", "pin", "4417", "oakfield"):
        assert word not in blob, f"{word!r} leaked into the prediction log"

    assert row["request_hash"] == m.sha256(SECRET)
    assert row["n_chars"] == len(SECRET)


def test_logged_columns_are_exactly_what_we_expect(api):
    """Pins the shape of the row. Adding a column is fine; adding one that
    carries content is what this catches."""
    client, _m, db = api
    client.post("/predict", json={"text": "hello there"})

    assert set(db.written[0]) == {
        "request_hash", "fine_tuned_output", "fine_tuned_confidence",
        "zero_shot_output", "zero_shot_confidence", "agree", "latency_ms",
        "served_by_experiment_id", "n_chars", "environment",
    }