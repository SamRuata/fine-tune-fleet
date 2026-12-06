"""Zero-shot baseline: classify SMS spam with no task-specific training.

The comparison this product is built around is pre-training alone versus
pre-training plus fine-tuning. This file is the first half -- an
off-the-shelf model that has never seen a single labelled SMS message,
asked to classify them anyway.

How a zero-shot classifier works: the model is an NLI (natural language
inference) model, trained to judge whether a premise entails a hypothesis.
To classify, each candidate label becomes a hypothesis -- "This text message
is spam." -- and the model's entailment score for that hypothesis becomes
the class score. No weights change. The task is smuggled in through wording.

TWO THINGS ARE FREE PARAMETERS even with no training, and the first version
of this script only tuned one of them, which produced a baseline that scored
BELOW a rule that never predicts spam:

  1. The label phrasing. Rewording moves macro-F1 by several points.
  2. The decision threshold. `argmax` over two entailment scores assumes the
     classes are equally likely. Spam is 12.4% of this corpus, so a 0.5
     cutoff over-flags massively: 412 of 679 ham messages in the first run.

Both are chosen jointly on the VALIDATION split and then applied, once, to
test. Choosing either on test would tune the baseline on the data used for
the headline comparison while the fine-tuned model gets no such privilege.

ROC-AUC is reported alongside, because it does not depend on the threshold
at all. It separates two very different claims: "the model cannot tell spam
from ham" (AUC near 0.5) and "the model ranks spam above ham but we asked
the question wrong" (high AUC, bad argmax macro-F1). Only the second is a
calibration problem, and only the second leaves the baseline worth beating.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from dotenv import load_dotenv
from supabase import create_client

from shared.corpus import LABEL_NAMES, MAX_LENGTH, fetch_split
from shared.metrics import bootstrap_ci, macro_f1, summarize

DEFAULT_MODEL = "typeform/distilbert-base-uncased-mnli"
ARTIFACT_DIR = Path("artifacts")

# labels[0] -> ham (class 0), labels[1] -> spam (class 1), always.
PHRASINGS: List[Dict] = [
    {
        "name": "terse",
        "template": "This text message is {}.",
        "labels": ["normal", "spam"],
    },
    {
        "name": "descriptive",
        "template": "This text message is {}.",
        "labels": [
            "a normal personal message",
            "an unsolicited promotional or scam message",
        ],
    },
    {
        "name": "intent",
        "template": "The purpose of this text message is {}.",
        "labels": [
            "to talk to someone the sender knows",
            "to advertise a prize, product, or paid service",
        ],
    },
]

# 0.02 .. 0.98. Fine enough to find the operating point, coarse enough that
# we are not fitting noise in 773 validation rows.
THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Rank-based ROC-AUC, ties averaged. No sklearn dependency.

    Equivalently: the probability that a randomly chosen spam message is
    scored above a randomly chosen ham message. 0.5 is coin-flipping.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    pos, n = y == 1, len(y)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    r = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        r[i:j + 1] = (i + 1 + j + 1) / 2.0  # mean rank across the tie group
        i = j + 1
    ranks = np.empty(n, dtype=float)
    ranks[order] = r
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def build_pipeline(model_name: str):
    from transformers import pipeline

    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    return pipeline("zero-shot-classification", model=model_name, device=-1)


def spam_scores(pipe, texts: Sequence[str], phrasing: Dict,
                batch_size: int = 16) -> List[float]:
    """P(spam) for every message under one phrasing.

    With multi_label=False the two candidate scores softmax to 1, so the
    spam score alone carries the whole decision and can be thresholded.

    Cost note: one forward pass per (text, candidate label) pair -- 776
    messages with 2 labels is 1,552 passes. A fine-tuned classifier needs
    one pass per message, half the work, for reasons unrelated to accuracy.
    """
    raw = pipe(
        list(texts),
        candidate_labels=phrasing["labels"],
        hypothesis_template=phrasing["template"],
        batch_size=batch_size,
        truncation=True,
    )
    if isinstance(raw, dict):
        raw = [raw]
    spam_label = phrasing["labels"][1]
    return [float(dict(zip(r["labels"], r["scores"]))[spam_label]) for r in raw]


def at_threshold(scores: Sequence[float], t: float) -> List[int]:
    return [int(s >= t) for s in scores]


def best_threshold(y_true: Sequence[int],
                   scores: Sequence[float]) -> Tuple[float, float]:
    """Threshold maximising macro-F1, ties broken toward 0.5.

    Tie-breaking toward the neutral cutoff matters: on 773 rows several
    thresholds often score identically, and the one nearest 0.5 is the
    least likely to be an artefact of this particular validation split.
    """
    best_t, best_f1 = 0.5, -1.0
    for t in THRESHOLD_GRID:
        f1 = macro_f1(y_true, at_threshold(scores, t))
        if f1 > best_f1 + 1e-12 or (
                abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def majority_floor(y_true: Sequence[int]) -> float:
    """What you score by never predicting spam.

    The corpus is 87.6% ham, so the do-nothing model is 87.6% ACCURATE --
    which is why accuracy is not the headline metric. Any baseline that
    does not clear this line is not a baseline worth beating.
    """
    return macro_f1(y_true, [0] * len(y_true))


def insert_experiment(client, row: Dict) -> int:
    from postgrest.exceptions import APIError

    try:
        res = client.table("experiments").insert(row).execute()
    except APIError:
        row = dict(row, headline_metric=row["macro_f1"])
        res = client.table("experiments").insert(row).execute()
    return int(res.data[0]["id"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrated zero-shot SMS spam baseline")
    ap.add_argument("--model", default=os.environ.get("ZERO_SHOT_MODEL", DEFAULT_MODEL))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sweep-limit", type=int, default=0)
    ap.add_argument("--phrasing", default="")
    ap.add_argument("--threshold", type=float, default=None,
                    help="skip threshold selection and force this cutoff")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_KEY"])

    val_texts, val_labels = fetch_split(client, "validation")
    test_texts, test_labels = fetch_split(client, "test")
    floor = majority_floor(test_labels)
    print(f"validation {len(val_texts):,} rows   test {len(test_texts):,} rows")
    print(f"model      {args.model}")
    print(f"floor      macro-F1 {floor:.4f} (predict ham for everything)\n")

    pipe = build_pipeline(args.model)

    candidates = ([p for p in PHRASINGS if p["name"] == args.phrasing]
                  if args.phrasing else PHRASINGS)

    vt, vl = val_texts, val_labels
    if args.sweep_limit:
        vt, vl = vt[:args.sweep_limit], vl[:args.sweep_limit]

    print(f"selecting phrasing x threshold on {len(vt):,} validation rows")
    print(f"{'phrasing':<13}{'AUC':>7}{'F1@0.5':>9}{'best t':>8}"
          f"{'F1@best':>9}{'secs':>7}")

    sweep: List[Dict] = []
    for p in candidates:
        t0 = time.time()
        sc = spam_scores(pipe, vt, p, args.batch_size)
        secs = time.time() - t0

        auc = roc_auc(vl, sc)
        f1_half = macro_f1(vl, at_threshold(sc, 0.5))
        t_best, f1_best = (args.threshold, macro_f1(vl, at_threshold(sc, args.threshold))) \
            if args.threshold is not None else best_threshold(vl, sc)

        sweep.append({"name": p["name"], "auc": auc, "f1_at_half": f1_half,
                      "threshold": t_best, "f1_at_best": f1_best,
                      "seconds": secs})
        print(f"{p['name']:<13}{auc:>7.3f}{f1_half:>9.4f}{t_best:>8.2f}"
              f"{f1_best:>9.4f}{secs:>7.1f}")

    best = max(sweep, key=lambda r: r["f1_at_best"])
    chosen = next(p for p in candidates if p["name"] == best["name"])
    threshold = best["threshold"]
    print(f"\nchosen     {chosen['name']} @ t={threshold:.2f}  "
          f"(validation macro-F1 {best['f1_at_best']:.4f}, "
          f"up from {best['f1_at_half']:.4f} at argmax)\n")

    # ---- the one scoring run on test --------------------------------------
    t0 = time.time()
    test_scores = spam_scores(pipe, test_texts, chosen, args.batch_size)
    duration = time.time() - t0

    preds = at_threshold(test_scores, threshold)
    s = summarize(test_labels, preds)
    ci_low, ci_high = bootstrap_ci(test_labels, preds)
    auc = roc_auc(test_labels, test_scores)
    f1_half = macro_f1(test_labels, at_threshold(test_scores, 0.5))

    print("test results")
    print(f"  macro-F1        {s['macro_f1']:.4f}  "
          f"95% CI [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"  vs floor        {s['macro_f1'] - floor:+.4f}")
    print(f"  macro-F1 @0.5   {f1_half:.4f}  "
          f"(calibration is worth {s['macro_f1'] - f1_half:+.4f})")
    print(f"  ROC-AUC         {auc:.4f}  (threshold-independent)")
    print(f"  accuracy        {s['accuracy']:.4f}")
    print(f"  spam precision  {s['spam_precision']:.3f}")
    print(f"  spam recall     {s['spam_recall']:.3f}")
    print(f"  seconds         {duration:.1f}  "
          f"({1000 * duration / len(test_texts):.0f} ms/message)")

    cm = s["confusion"]
    print("\n  confusion         pred ham  pred spam")
    for i, name in enumerate(LABEL_NAMES):
        print(f"    true {name:<5}{cm[i][0]:>12}{cm[i][1]:>11}")

    # Did the validation-chosen threshold generalise, or did we fit noise?
    t_oracle, f1_oracle = best_threshold(test_labels, test_scores)
    print(f"\n  honesty check: best POSSIBLE test threshold is {t_oracle:.2f} "
          f"-> {f1_oracle:.4f}")
    print(f"                 we used {threshold:.2f} -> {s['macro_f1']:.4f}  "
          f"(gap {f1_oracle - s['macro_f1']:.4f})")

    # Per-row scores are kept because the paired bootstrap later needs BOTH
    # models' answers on the SAME rows in the same order. Two independently
    # computed macro-F1 numbers cannot tell you whether a gap is real.
    ARTIFACT_DIR.mkdir(exist_ok=True)
    pred_path = ARTIFACT_DIR / "baseline_test_preds.json"
    pred_path.write_text(json.dumps({
        "model": args.model, "phrasing": chosen, "threshold": threshold,
        "split": "test", "n": len(test_texts),
        "y_true": list(map(int, test_labels)), "y_pred": preds,
        "spam_score": test_scores, "sweep": sweep,
        "metrics": {k: v for k, v in s.items() if k != "per_class"},
        "roc_auc": auc, "macro_f1_at_half": f1_half,
        "ci": [ci_low, ci_high], "seconds": duration,
    }, indent=2))
    print(f"\nwrote {pred_path}")

    if args.no_write:
        print("skipped experiments row (--no-write)")
        return 0

    row = {
        "name": f"zero_shot_{chosen['name']}_t{threshold:.2f}",
        "base_model": "zero_shot",
        "lr": None,
        "batch_size": args.batch_size,
        "epochs": 0,                 # zero gradient steps, by definition
        "headline_metric": "macro_f1",
        "duration_seconds": round(duration, 2),
        "seed": 42,
        "max_length": MAX_LENGTH,
        "accuracy": s["accuracy"],
        "macro_f1": s["macro_f1"],
        "spam_precision": s["spam_precision"],
        "spam_recall": s["spam_recall"],
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_train": 0,                # saw no labelled training text
        "n_test": s["n"],
        "confusion": cm,
        "checkpoint_path": None,
        "quantized": False,
        "notes": (f"calibrated zero-shot NLI, {args.model}; "
                  f"template={chosen['template']!r}; "
                  f"labels={chosen['labels']!r}; threshold={threshold:.2f} "
                  f"chosen on validation; ROC-AUC {auc:.4f}; "
                  f"argmax macro-F1 would be {f1_half:.4f}; "
                  f"773 validation rows used for selection, scored once on test"),
    }
    exp_id = insert_experiment(client, row)
    print(f"wrote experiments row id={exp_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())