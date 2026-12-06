"""Int8 dynamic quantization: the deployment decision, measured.

Render's free tier gives 512 MB of RAM and 0.1 CPU. A fine-tuned DistilBERT
is ~265 MB of float32 weights, and torch's own runtime wants a couple of
hundred more. That does not fit, which is not a hypothetical -- Topic 5 spent
hours on 502s discovering exactly this ceiling.

Dynamic quantization replaces every Linear layer's float32 weights with int8
and dequantizes on the fly during the forward pass. Weights shrink ~4x.
Activations stay float, and only Linear layers are converted, so this is a
weight-compression technique rather than full integer inference -- which is
why the accuracy cost is usually small and why it needs no calibration data.

What this script measures, rather than assumes:
  - size on disk, fp32 vs int8
  - single-message latency, which is what a user of the API actually waits
  - macro-F1 on the same 776 test rows, with a PAIRED bootstrap on the
    difference, so "quantization cost us nothing measurable" is a claim with
    an interval attached instead of a shrug

A quantized model is saved two ways. The state_dict is the portable form.
The pickled module is what the API loads, because reconstructing a state_dict
requires instantiating the fp32 model first -- a 265 MB spike at startup,
which is the whole thing we are trying to avoid on a 512 MB box. That
couples the file to the pinned torch/transformers versions, which is a real
cost, accepted deliberately and recorded here.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from dotenv import load_dotenv
from supabase import create_client

from shared.corpus import LABEL_NAMES, MAX_LENGTH, fetch_split, tokenizer
from shared.metrics import (bootstrap_ci, macro_f1, paired_bootstrap_delta,
                            summarize)

ARTIFACT_DIR = Path("artifacts")
CKPT_DIR = Path("checkpoints")
FP32_DIR = CKPT_DIR / "best"
INT8_PICKLE = CKPT_DIR / "best_int8.pt"
INT8_STATE = CKPT_DIR / "best_int8_state.pt"


def dir_size_mb(path: Path) -> float:
    """Weights only. Tokenizer files are kilobytes and would muddy the
    comparison the README is making."""
    total = sum(f.stat().st_size for f in path.rglob("*")
                if f.is_file() and f.suffix in (".safetensors", ".bin"))
    return total / 1e6


def load_fp32(path: Path):
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(str(path))
    model.eval()
    return model


def quantize(model):
    """int8 on Linear layers only.

    Embeddings are left alone: quantize_dynamic does not handle them, and in
    DistilBERT they are ~23M of the 67M parameters, so the achievable saving
    is bounded well above 4x overall. Worth saying plainly rather than
    claiming a clean 4x.
    """
    return torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def batched_probs(model, tok, texts: Sequence[str],
                  batch_size: int = 32) -> np.ndarray:
    out: List[float] = []
    for i in range(0, len(texts), batch_size):
        chunk = list(texts[i:i + batch_size])
        enc = tok(chunk, truncation=True, max_length=MAX_LENGTH,
                  padding=True, return_tensors="pt")
        logits = model(**enc).logits
        out.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return np.asarray(out)


@torch.no_grad()
def single_latency(model, tok, texts: Sequence[str],
                   n: int = 60) -> Tuple[float, float]:
    """p50 and p95 for one message at a time, unbatched.

    Batched throughput is the wrong number for this product: the API serves
    one message per request, so a batch of 32 flatters it. Five untimed
    warmup passes first, because the first forward pass through a freshly
    loaded model pays one-off allocation costs that no real request pays.
    """
    sample = list(texts[:n])
    for t in sample[:5]:
        model(**tok(t, truncation=True, max_length=MAX_LENGTH,
                    return_tensors="pt"))

    times: List[float] = []
    for t in sample:
        enc = tok(t, truncation=True, max_length=MAX_LENGTH,
                  return_tensors="pt")
        t0 = time.perf_counter()
        model(**enc)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def insert_experiment(client, row: Dict) -> int:
    from postgrest.exceptions import APIError

    try:
        res = client.table("experiments").insert(row).execute()
    except APIError:
        row = dict(row, headline_metric=row["macro_f1"])
        res = client.table("experiments").insert(row).execute()
    return int(res.data[0]["id"])


def main() -> int:
    ap = argparse.ArgumentParser(description="int8 quantization comparison")
    ap.add_argument("--checkpoint", default=str(FP32_DIR))
    ap.add_argument("--latency-n", type=int, default=60)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    fp32_dir = Path(args.checkpoint)
    if not fp32_dir.exists():
        print(f"no checkpoint at {fp32_dir} -- run src.finetune first")
        return 1

    load_dotenv()
    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_KEY"])

    torch.set_num_threads(max(1, (os.cpu_count() or 2)))

    te_texts, te_labels = fetch_split(client, "test")
    print(f"test {len(te_texts):,} rows   checkpoint {fp32_dir}")

    # The threshold chosen on validation during the sweep. Reusing it means
    # fp32 and int8 are compared under the identical decision rule; retuning
    # for int8 would confound quantization with recalibration.
    ft_path = ARTIFACT_DIR / "finetuned_test_preds.json"
    threshold = 0.5
    if ft_path.exists():
        threshold = float(json.loads(ft_path.read_text())["threshold"])
    print(f"threshold {threshold:.2f} (carried over from the sweep)\n")

    # ---- fp32 -------------------------------------------------------------
    model = load_fp32(fp32_dir)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_mb = dir_size_mb(fp32_dir)

    probs_fp32 = batched_probs(model, tokenizer(), te_texts)
    p50_fp32, p95_fp32 = single_latency(model, tokenizer(), te_texts,
                                        args.latency_n)
    preds_fp32 = (probs_fp32 >= threshold).astype(int)
    s_fp32 = summarize(te_labels, preds_fp32)
    ci_fp32 = bootstrap_ci(te_labels, preds_fp32)

    # ---- int8 -------------------------------------------------------------
    qmodel = quantize(model)
    torch.save(qmodel.state_dict(), INT8_STATE)
    torch.save(qmodel, INT8_PICKLE)
    int8_mb = INT8_PICKLE.stat().st_size / 1e6

    probs_int8 = batched_probs(qmodel, tokenizer(), te_texts)
    p50_int8, p95_int8 = single_latency(qmodel, tokenizer(), te_texts,
                                        args.latency_n)
    preds_int8 = (probs_int8 >= threshold).astype(int)
    s_int8 = summarize(te_labels, preds_int8)
    ci_int8 = bootstrap_ci(te_labels, preds_int8)

    del model
    gc.collect()

    # ---- the comparison ---------------------------------------------------
    print(f"{'':<22}{'fp32':>12}{'int8':>12}{'change':>12}")
    rows = [
        ("weights on disk (MB)", fp32_mb, int8_mb),
        ("macro-F1", s_fp32["macro_f1"], s_int8["macro_f1"]),
        ("accuracy", s_fp32["accuracy"], s_int8["accuracy"]),
        ("spam precision", s_fp32["spam_precision"], s_int8["spam_precision"]),
        ("spam recall", s_fp32["spam_recall"], s_int8["spam_recall"]),
        ("latency p50 (ms)", p50_fp32, p50_int8),
        ("latency p95 (ms)", p95_fp32, p95_int8),
    ]
    for label, a, b in rows:
        print(f"{label:<22}{a:>12.4f}{b:>12.4f}{b - a:>+12.4f}")

    print(f"\n  size ratio       {fp32_mb / max(int8_mb, 1e-9):.2f}x smaller")
    print(f"  speed ratio      {p50_fp32 / max(p50_int8, 1e-9):.2f}x faster at p50")
    print(f"  parameters       {n_params:,} (unchanged -- only their width changed)")
    print(f"  fp32 CI          [{ci_fp32[0]:.4f}, {ci_fp32[1]:.4f}]")
    print(f"  int8 CI          [{ci_int8[0]:.4f}, {ci_int8[1]:.4f}]")

    d = paired_bootstrap_delta(te_labels, preds_fp32, preds_int8)
    print(f"\n  paired delta (fp32 - int8)  {d['delta']:+.4f}  "
          f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    print(f"  CI excludes zero            {d['excludes_zero']}")
    disagree = int((preds_fp32 != preds_int8).sum())
    print(f"  rows they disagree on       {disagree} of {len(te_labels)}")
    if not d["excludes_zero"]:
        print("  -> no measurable accuracy cost at this test-set size")

    cm = s_int8["confusion"]
    print("\n  int8 confusion    pred ham  pred spam")
    for i, name in enumerate(LABEL_NAMES):
        print(f"    true {name:<5}{cm[i][0]:>12}{cm[i][1]:>11}")

    ARTIFACT_DIR.mkdir(exist_ok=True)
    (ARTIFACT_DIR / "quantization.json").write_text(json.dumps({
        "checkpoint": str(fp32_dir), "threshold": threshold,
        "n_params": n_params,
        "fp32": {"mb": fp32_mb, "p50_ms": p50_fp32, "p95_ms": p95_fp32,
                 "metrics": {k: v for k, v in s_fp32.items()
                             if k != "per_class"}, "ci": list(ci_fp32)},
        "int8": {"mb": int8_mb, "p50_ms": p50_int8, "p95_ms": p95_int8,
                 "metrics": {k: v for k, v in s_int8.items()
                             if k != "per_class"}, "ci": list(ci_int8)},
        "paired_delta": d, "disagreements": disagree,
        "y_pred_int8": preds_int8.tolist(),
        "spam_prob_int8": probs_int8.tolist(),
    }, indent=2))
    print(f"\nwrote {ARTIFACT_DIR / 'quantization.json'}")
    print(f"wrote {INT8_PICKLE} ({int8_mb:.1f} MB) and {INT8_STATE}")

    if args.no_write:
        print("skipped experiments row (--no-write)")
        return 0

    exp_id = insert_experiment(client, {
        "name": "finetune_best_int8",
        "base_model": "distilbert-base-uncased",
        "lr": None, "batch_size": 1, "epochs": 0,
        "headline_metric": "macro_f1",
        "duration_seconds": 0,
        "seed": 42, "max_length": MAX_LENGTH,
        "accuracy": s_int8["accuracy"], "macro_f1": s_int8["macro_f1"],
        "spam_precision": s_int8["spam_precision"],
        "spam_recall": s_int8["spam_recall"],
        "ci_low": ci_int8[0], "ci_high": ci_int8[1],
        "n_train": 0, "n_test": s_int8["n"], "confusion": cm,
        "checkpoint_path": str(INT8_PICKLE), "quantized": True,
        "notes": (f"int8 dynamic quantization of the sweep winner, Linear "
                  f"layers only; no retraining, threshold {threshold:.2f} "
                  f"carried over; {fp32_mb:.0f} MB -> {int8_mb:.0f} MB; "
                  f"p50 {p50_fp32:.0f} -> {p50_int8:.0f} ms; "
                  f"macro-F1 delta vs fp32 {-d['delta']:+.4f} "
                  f"CI [{-d['ci_high']:+.4f}, {-d['ci_low']:+.4f}]; "
                  f"{disagree} of {len(te_labels)} rows changed"),
    })
    print(f"wrote experiments row id={exp_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())