"""Quantize the zero-shot baseline and publish it, so Render can serve it.

The rubric requires /predict_zero_shot to return the baseline's output for
the same input /predict classifies. The obvious blocker is memory: the NLI
model is 268 MB in float32 and the fine-tuned model is another 268 MB, and
512 MB holds neither pair.

Two changes together make it fit. This script converts the baseline to int8
once, offline, and publishes the 139 MB result beside the fine-tuned model
on the Hub. api/main.py then keeps ONE model resident at a time and swaps
on demand, so the steady state is ~139 MB regardless of which endpoint was
called last.

The cost is real and is reported rather than hidden: alternating between
the two endpoints forces a swap, and the swap time shows up in load_ms.
After the first download the weights are on the container's disk, so a swap
is a local read rather than a fetch from the Hub.

Accuracy is re-measured on the same 776 test rows rather than assumed. The
baseline's published numbers have to describe the artifact actually being
served, not its float32 ancestor.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from supabase import create_client

from shared.corpus import fetch_split
from shared.metrics import bootstrap_ci, macro_f1, summarize

ARTIFACT_DIR = Path("artifacts")
CKPT_DIR = Path("checkpoints")
OUT = CKPT_DIR / "zero_shot_int8.pt"

DEFAULT_MODEL = "typeform/distilbert-base-uncased-mnli"


def main() -> int:
    ap = argparse.ArgumentParser(description="int8 the zero-shot baseline")
    ap.add_argument("--model", default=os.environ.get("ZERO_SHOT_MODEL",
                                                      DEFAULT_MODEL))
    ap.add_argument("--filename", default="zero_shot_int8.pt")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_KEY"])
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    torch.set_grad_enabled(False)

    base = json.loads((ARTIFACT_DIR / "baseline_test_preds.json").read_text())
    phrasing, threshold = base["phrasing"], base["threshold"]
    te_texts, te_labels = fetch_split(client, "test")
    print(f"test {len(te_texts):,} rows   phrasing {phrasing['name']}   "
          f"threshold {threshold:.2f}\n")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()

    qmodel = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
    del model

    CKPT_DIR.mkdir(exist_ok=True)
    torch.save(qmodel, OUT)
    mb = OUT.stat().st_size / 1e6
    print(f"int8 baseline -> {OUT} ({mb:.1f} MB)")

    # Re-score with the int8 weights. The entailment scores are computed the
    # same way the pipeline does it: premise = message, hypothesis = the
    # candidate label in the template, softmax over the two candidates'
    # entailment logits.
    ent = _entailment_index(qmodel)
    t0 = time.time()
    probs = []
    for text in te_texts:
        scores = []
        for label in phrasing["labels"]:
            enc = tok(text, phrasing["template"].format(label),
                      truncation=True, max_length=128, return_tensors="pt")
            scores.append(float(qmodel(**enc).logits[0, ent]))
        e = np.exp(np.array(scores) - max(scores))
        probs.append(float((e / e.sum())[1]))
    seconds = time.time() - t0

    preds = [int(p >= threshold) for p in probs]
    s = summarize(te_labels, preds)
    lo, hi = bootstrap_ci(te_labels, preds)

    fp32_f1 = base["metrics"]["macro_f1"]
    print(f"\n  fp32 macro-F1   {fp32_f1:.4f}")
    print(f"  int8 macro-F1   {s['macro_f1']:.4f}  "
          f"({s['macro_f1'] - fp32_f1:+.4f})")
    print(f"  95% CI          [{lo:.4f}, {hi:.4f}]")
    print(f"  spam P / R      {s['spam_precision']:.3f} / "
          f"{s['spam_recall']:.3f}")
    print(f"  {1000 * seconds / len(te_texts):.0f} ms/message "
          f"(2 forward passes)")

    (ARTIFACT_DIR / "baseline_int8.json").write_text(json.dumps({
        "model": args.model, "phrasing": phrasing, "threshold": threshold,
        "mb": mb, "y_true": list(map(int, te_labels)), "y_pred": preds,
        "spam_score": probs, "ci": [lo, hi],
        "metrics": {k: v for k, v in s.items() if k != "per_class"},
        "fp32_macro_f1": fp32_f1, "seconds": seconds,
    }, indent=2))

    if args.no_upload:
        print("\nskipped upload (--no-upload)")
        return 0

    repo_id, token = os.environ.get("HF_REPO_ID"), os.environ.get("HF_TOKEN")
    if not repo_id or not token:
        print("set HF_REPO_ID and HF_TOKEN in .env to upload")
        return 1

    from huggingface_hub import HfApi

    print(f"\nuploading -> {repo_id}/{args.filename}")
    HfApi(token=token).upload_file(
        path_or_fileobj=str(OUT), path_in_repo=args.filename,
        repo_id=repo_id, repo_type="model",
        commit_message="int8 zero-shot NLI baseline for 512 MB serving")
    print(f"done: https://huggingface.co/{repo_id}/blob/main/{args.filename}")
    return 0


def _entailment_index(model) -> int:
    """Which logit means 'entailment' for this checkpoint.

    MNLI label order is not standardised across checkpoints, so reading it
    from the config beats hard-coding 2 and silently scoring contradiction.
    """
    id2label = getattr(model.config, "id2label", {}) or {}
    for i, name in id2label.items():
        if str(name).lower().startswith("entail"):
            return int(i)
    return len(id2label) - 1 if id2label else 2


if __name__ == "__main__":
    raise SystemExit(main())