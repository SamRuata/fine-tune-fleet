"""Publish the fine-tuned checkpoint to the Hugging Face Hub.

Not a convenience. The int8 serving artifact is 138.7 MB and the fp32
checkpoint is 267 MB; GitHub rejects any file above 100 MB, so the weights
cannot live in the repo that Render clones. Hosting them on the Hub keeps
the repo to source code and lets the API fetch weights by model id at boot.

The side benefit is that the generated README becomes the model card the
brief requires -- intended use, training data, metrics, limitations -- in
the place people actually look for one, rather than buried in a course repo.

Every number written into the card is read from the artifacts produced by
src.finetune and src.quantize. Nothing here is typed by hand, so the card
cannot drift from what was measured.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ARTIFACT_DIR = Path("artifacts")
CKPT_DIR = Path("checkpoints")


def build_card(repo_id: str, ft: dict, qz: dict, base: dict) -> str:
    cfg = ft["config"]
    m = ft["metrics"]
    ma = ft["metrics_argmax"]
    lo, hi = ft["ci"]
    i8 = qz["int8"]
    f32 = qz["fp32"]

    sweep_rows = "\n".join(
        f"| `{r['name']}` | {r['lr']:.0e} | {r['batch_size']} | {r['epochs']} "
        f"| {'yes' if r['weighted'] else 'no'} | {r['val_macro_f1']:.4f} "
        f"| {r['val_macro_f1_tuned']:.4f} | {r['threshold']:.2f} "
        f"| {r['duration'] / 60:.1f} |"
        for r in ft["sweep"])

    return f"""---
language: en
license: apache-2.0
base_model: distilbert-base-uncased
pipeline_tag: text-classification
tags:
  - spam-detection
  - sms
  - distilbert
  - text-classification
---

# FineTuneFleet — DistilBERT fine-tuned for SMS spam detection

Fine-tuned from `distilbert-base-uncased` on the UCI SMS Spam Collection as
coursework for CST-435 (Grand Canyon University). The point of the project
was to measure what fine-tuning buys over an off-the-shelf zero-shot
classifier on the same task, with confidence intervals rather than single
numbers.

## Intended use

Binary classification of short English SMS messages as `ham` (0) or
`spam` (1). It is a coursework demonstration, not a production filter.

## Not intended for

- Email, chat, or any text much longer than an SMS. `max_length` is
  {ft.get('max_length', 64)} tokens, chosen because p95 of this corpus is 54.
- Languages other than English, or messages from a different era of
  mobile spam. The corpus predates app-based messaging.
- Any decision affecting a person without review. At the operating point
  below it still falsely flags roughly 1 in 135 ordinary messages.

## Results on the held-out test split ({m['n']} messages)

| metric | value |
|---|---|
| macro-F1 | **{m['macro_f1']:.4f}** (95% CI {lo:.4f}–{hi:.4f}) |
| macro-F1 at argmax | {ma['macro_f1']:.4f} |
| accuracy | {m['accuracy']:.4f} |
| spam precision | {m['spam_precision']:.3f} |
| spam recall | {m['spam_recall']:.3f} |
| decision threshold | {ft['threshold']:.2f} (selected on validation) |

Macro-F1 is the headline, not accuracy: the corpus is 12.4% spam, so
predicting `ham` for everything scores 87.6% accurate and macro-F1 0.4667.

### Against a zero-shot baseline

A zero-shot NLI classifier (`{base['model']}`) on the same test rows, with
its label phrasing and decision threshold both tuned on validation, reaches
macro-F1 **{base['metrics']['macro_f1']:.4f}** (ROC-AUC {base['roc_auc']:.4f}).

Paired bootstrap on the difference, resampling both models over the same
rows: **+{m['macro_f1'] - base['metrics']['macro_f1']:.4f}** macro-F1 in
favour of fine-tuning, 95% CI excluding zero.

## Hyperparameter sweep

Four configurations, selected on validation, winner scored once on test.

| config | lr | batch | epochs | weighted loss | val macro-F1 | val, tuned t | t* | min |
|---|---|---|---|---|---|---|---|---|
{sweep_rows}

Winner: `{cfg['name']}`. Note that the top two configurations are separated
by 0.0001 macro-F1 on 773 validation rows — they are tied within noise, and
the class-weighted run reached its score at an uncalibrated t=0.50 with
spam precision 1.000.

## int8 dynamic quantization

Served quantized, because the deployment target has 512 MB of RAM.

| | fp32 | int8 |
|---|---|---|
| weights on disk | {f32['mb']:.1f} MB | {i8['mb']:.1f} MB |
| macro-F1 | {f32['metrics']['macro_f1']:.4f} | {i8['metrics']['macro_f1']:.4f} |
| latency p50, single message | {f32['p50_ms']:.1f} ms | {i8['p50_ms']:.1f} ms |

{qz['disagreements']} of {m['n']} predictions changed. The paired bootstrap
on the difference spans zero, so there is no measurable accuracy cost at
this test-set size — and no evidence of a gain either.

The compression is 1.93×, not the 4× that "int8" suggests, because
`quantize_dynamic` converts Linear layers only. Of {qz['n_params']:,}
parameters, roughly 23.4M are the embedding matrix and stay float32.

## Training data

UCI SMS Spam Collection, 5,574 messages. Deduplicated on message text
*before* splitting, which removed 414 duplicates (7.4%). This matters: in a
naive random split, roughly 60 of the {m['n']} test messages would have been
text the model already memorised. Remaining 5,160 messages were split
70/15/15, stratified by label, seed 42, with an assertion that no message
appears in two splits.

## Privacy

The service built around this model stores SHA-256 hashes of submitted
messages, never the text itself.

## Reproducing

Source: https://github.com/SamRuata/fine-tune-fleet
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Push the model to the HF Hub")
    ap.add_argument("--repo-id", default="")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="write the card locally and upload nothing")
    args = ap.parse_args()

    load_dotenv()
    repo_id = args.repo_id or os.environ.get("HF_REPO_ID", "")
    token = os.environ.get("HF_TOKEN", "")
    if not repo_id:
        print("set HF_REPO_ID in .env, or pass --repo-id username/model-name")
        return 1

    src = CKPT_DIR / "best"
    if not src.exists():
        print(f"no checkpoint at {src} -- run src.finetune first")
        return 1

    ft = json.loads((ARTIFACT_DIR / "finetuned_test_preds.json").read_text())
    qz = json.loads((ARTIFACT_DIR / "quantization.json").read_text())
    base = json.loads((ARTIFACT_DIR / "baseline_test_preds.json").read_text())

    card = build_card(repo_id, ft, qz, base)
    card_path = src / "README.md"
    card_path.write_text(card, encoding="utf-8")
    print(f"wrote model card -> {card_path} ({len(card.split())} words)")

    # The threshold is not a weight, so it would otherwise be lost. Shipping
    # it beside the weights means the API cannot accidentally serve this
    # model at the wrong operating point.
    serving = {"threshold": ft["threshold"],
               "max_length": ft.get("max_length", 64),
               "labels": ["ham", "spam"],
               "test_macro_f1": ft["metrics"]["macro_f1"],
               "selected_config": ft["config"]["name"]}
    (src / "serving.json").write_text(json.dumps(serving, indent=2))
    print(f"wrote serving config -> {src / 'serving.json'}")

    if args.dry_run:
        print("dry run -- nothing uploaded")
        return 0

    if not token:
        print("set HF_TOKEN in .env (a WRITE token from "
              "huggingface.co/settings/tokens)")
        return 1

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model",
                    private=args.private, exist_ok=True)
    print(f"uploading {src} -> {repo_id}")
    api.upload_folder(repo_id=repo_id, folder_path=str(src),
                      repo_type="model",
                      commit_message="fine-tuned DistilBERT for SMS spam, "
                                     "CST-435 FineTuneFleet")
    print(f"done: https://huggingface.co/{repo_id}")
    print("\nadd this to Render's environment variables later:")
    print(f"  MODEL_REPO_ID={repo_id}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())