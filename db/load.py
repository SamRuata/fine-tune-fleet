"""Load the SMS Spam Collection into Supabase as the `documents` table.

    python -m db.load              # 70/15/15 stratified split, seed 42
    python -m db.load --replace    # wipe `documents` first
    python -m db.load --dry-run    # report the stats, write nothing

Three things this does that a naive loader would not, and that the README
has to be able to defend:

  1. **Deduplicates before splitting.** The SMS Spam Collection contains
     several hundred exactly repeated messages -- the same "Sorry, I'll call
     later" appears many times. Splitting first and deduplicating never would
     put identical text in train and test, and the model would be scored on
     messages it had memorised. The dedupe happens first, so no message can
     appear in two splits.
  2. **Stratifies.** The corpus is roughly 13% spam. A random split leaves
     each split's spam rate to chance, and with 836 test rows that wobble is
     large enough to move macro-F1 by a point. Each class is split
     separately, so every split has the same balance.
  3. **Reports the distributions it based decisions on** -- class balance per
     split and token-length percentiles -- because `max_length` is chosen
     from that second number and the README has to show the working.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from typing import Dict, List, Tuple

from dotenv import load_dotenv

SEED = 42
SPLITS = {"train": 0.70, "validation": 0.15, "test": 0.15}
BATCH = 500
LABEL_NAMES = {0: "ham", 1: "spam"}


# ---------------------------------------------------------------------------
# Acquire
# ---------------------------------------------------------------------------
def fetch_rows() -> List[Tuple[str, int]]:
    """Return ``[(text, label)]`` from the Hugging Face hub.

    The brief asks for `datasets`, so that is the first path. The parquet
    fallback exists because a previous product in this course hit a dead
    upstream host mid-build; it reads the same files the library would.
    """
    try:
        from datasets import load_dataset

        print("loading ucirvine/sms_spam via datasets")
        ds = load_dataset("ucirvine/sms_spam", split="train")
        return [(r["sms"], int(r["label"])) for r in ds]
    except Exception as exc:                                   # noqa: BLE001
        print(f"  datasets failed ({type(exc).__name__}); trying parquet")

    import pandas as pd

    url = ("https://huggingface.co/datasets/ucirvine/sms_spam/"
           "resolve/main/plain_text/train-00000-of-00001.parquet")
    df = pd.read_parquet(url)
    text_col = "sms" if "sms" in df.columns else df.columns[0]
    label_col = "label" if "label" in df.columns else df.columns[1]
    return [(str(t), int(l)) for t, l in zip(df[text_col], df[label_col])]


# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------
def clean(rows: List[Tuple[str, int]]) -> Tuple[List[Tuple[str, int]], Dict]:
    """Strip, drop empties, and remove exact duplicate messages.

    Deduplication is on the message text alone, not on (text, label): if the
    same string carries two different labels the corpus disagrees with
    itself, and keeping both would guarantee one of them is scored wrong.
    Those conflicts are counted and dropped entirely.
    """
    stripped = [(t.strip(), l) for t, l in rows]
    empty = sum(1 for t, _ in stripped if not t)
    stripped = [(t, l) for t, l in stripped if t]

    by_text: Dict[str, set] = {}
    for text, label in stripped:
        by_text.setdefault(text, set()).add(label)

    conflicts = {t for t, labels in by_text.items() if len(labels) > 1}
    unique = [(t, next(iter(labels))) for t, labels in by_text.items()
              if t not in conflicts]
    unique.sort(key=lambda p: p[0])          # deterministic order before shuffle

    return unique, {
        "raw": len(rows),
        "empty_dropped": empty,
        "duplicates_dropped": len(stripped) - len(by_text),
        "label_conflicts_dropped": len(conflicts),
        "kept": len(unique),
    }


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def stratified_split(rows: List[Tuple[str, int]],
                     seed: int = SEED) -> Dict[str, List[Tuple[str, int]]]:
    """Split each class separately so every split has the same spam rate."""
    out: Dict[str, List[Tuple[str, int]]] = {k: [] for k in SPLITS}

    for label in (0, 1):
        subset = [r for r in rows if r[1] == label]
        random.Random(seed + label).shuffle(subset)

        n = len(subset)
        n_train = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["validation"])
        out["train"] += subset[:n_train]
        out["validation"] += subset[n_train:n_train + n_val]
        out["test"] += subset[n_train + n_val:]

    for key in out:
        random.Random(seed).shuffle(out[key])
    return out


def token_percentiles(texts: List[str]) -> Dict[str, int]:
    """Token-length distribution under the model's own tokenizer.

    `max_length` is chosen from this, so it is measured rather than guessed.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    lengths = sorted(len(tok.encode(t, add_special_tokens=True))
                     for t in texts)

    def pct(p: float) -> int:
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))]

    return {"p50": pct(0.50), "p90": pct(0.90), "p95": pct(0.95),
            "p99": pct(0.99), "max": lengths[-1],
            "over_64": sum(1 for n in lengths if n > 64),
            "over_128": sum(1 for n in lengths if n > 128)}


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = fetch_rows()
    unique, stats = clean(rows)

    print(f"\nraw rows               {stats['raw']:,}")
    print(f"  empty dropped        {stats['empty_dropped']:,}")
    print(f"  duplicates dropped   {stats['duplicates_dropped']:,}")
    print(f"  label conflicts      {stats['label_conflicts_dropped']:,}")
    print(f"  kept                 {stats['kept']:,}")

    spam = sum(1 for _, l in unique if l == 1)
    print(f"\nclass balance          {spam:,} spam / {len(unique) - spam:,} ham"
          f"  ({100 * spam / len(unique):.1f}% spam)")

    splits = stratified_split(unique)
    print("\nsplit                  rows    spam    spam %")
    for name in ("train", "validation", "test"):
        part = splits[name]
        s = sum(1 for _, l in part if l == 1)
        print(f"  {name:<18} {len(part):>5,}   {s:>5,}    "
              f"{100 * s / len(part):.1f}%")

    # Leakage check: the whole point of deduplicating first.
    seen: Dict[str, str] = {}
    overlaps = 0
    for name, part in splits.items():
        for text, _ in part:
            if text in seen and seen[text] != name:
                overlaps += 1
            seen[text] = name
    print(f"\ntexts in >1 split      {overlaps}  (must be 0)")
    if overlaps:
        raise SystemExit("leakage detected; aborting")

    print("\ntoken lengths (distilbert tokenizer, with special tokens)")
    pcts = token_percentiles([t for t, _ in unique])
    print(f"  p50 {pcts['p50']}   p90 {pcts['p90']}   p95 {pcts['p95']}   "
          f"p99 {pcts['p99']}   max {pcts['max']}")
    print(f"  over 64 tokens  {pcts['over_64']:,} "
          f"({100 * pcts['over_64'] / len(unique):.1f}%)")
    print(f"  over 128 tokens {pcts['over_128']:,} "
          f"({100 * pcts['over_128'] / len(unique):.1f}%)")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    load_dotenv()
    from supabase import create_client

    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_KEY"])

    existing = client.table("documents").select("id", count="exact").limit(1).execute()
    if existing.count and not args.replace:
        print(f"\n`documents` already holds {existing.count:,} rows. "
              f"Re-run with --replace to reload.")
        return 1
    if args.replace and existing.count:
        print(f"\ndeleting {existing.count:,} existing rows")
        client.table("documents").delete().neq("id", 0).execute()

    payload = []
    for name, part in splits.items():
        for text, label in part:
            payload.append({
                "text": text,
                "label_or_summary": LABEL_NAMES[label],
                "label": label,
                "split": name,
                "n_chars": len(text),
                "n_words": len(text.split()),
            })

    print(f"\ninserting {len(payload):,} rows in batches of {BATCH}")
    for start in range(0, len(payload), BATCH):
        client.table("documents").insert(payload[start:start + BATCH]).execute()
        print(f"\r  {min(start + BATCH, len(payload)):,} / {len(payload):,}",
              end="", flush=True)
    print()

    for name in ("train", "validation", "test"):
        res = (client.table("documents").select("id", count="exact")
               .eq("split", name).limit(1).execute())
        print(f"  {name:<12} {res.count:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())