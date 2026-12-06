"""Fine-tuning DistilBERT on the SMS corpus, and the comparison that follows.

This is the second half of the product's argument. The baseline showed what
pre-training alone can do: ROC-AUC 0.71, macro-F1 0.66 once the decision
threshold was calibrated on validation. Here the same size of model gets to
update its weights on 3,611 labelled messages.

Four configurations are trained, not one, because a single run cannot tell
you whether a result came from fine-tuning or from a lucky learning rate.
Each writes its own `experiments` row, so the sweep is auditable rather than
a claim. Selection happens on VALIDATION; the winner is scored once on TEST.

Two symmetry decisions, both deliberate:

  1. The fine-tuned model gets its decision threshold tuned on validation
     too. The baseline got that privilege, so withholding it here would
     flatter fine-tuning. Both argmax and tuned numbers are reported.
  2. The comparison against the baseline is a PAIRED bootstrap over the same
     776 test rows in the same order, not two independent intervals. Shared
     row difficulty cancels, so what is left is the gap between the models.

One configuration uses a class-weighted loss. At 12.4% spam the unweighted
cross-entropy is free to underpredict the rare class, and whether weighting
helps is an empirical question this sweep answers rather than assumes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from dotenv import load_dotenv
from supabase import create_client

from shared.corpus import BASE_MODEL, LABEL_NAMES, MAX_LENGTH, fetch_split, tokenizer
from shared.metrics import (bootstrap_ci, macro_f1, paired_bootstrap_delta,
                            summarize)

ARTIFACT_DIR = Path("artifacts")
RUN_DIR = Path("runs")
CKPT_DIR = Path("checkpoints")

THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)

# Four recipes. Varying lr and batch size together is deliberate: the two
# interact (a larger batch gives a less noisy gradient, which tolerates a
# larger step), so sweeping them independently would be dishonest about what
# was actually compared.
CONFIGS: List[Dict] = [
    {"name": "lr3e5_bs16_e3",  "lr": 3e-5, "batch_size": 16, "epochs": 3,
     "weighted": False},
    {"name": "lr5e5_bs32_e3",  "lr": 5e-5, "batch_size": 32, "epochs": 3,
     "weighted": False},
    {"name": "lr2e5_bs16_e4",  "lr": 2e-5, "batch_size": 16, "epochs": 4,
     "weighted": False},
    {"name": "lr3e5_bs16_e3_w", "lr": 3e-5, "batch_size": 16, "epochs": 3,
     "weighted": True},
]


class SpamDataset(torch.utils.data.Dataset):
    """Pre-tokenized, unpadded. The collator pads each batch to its own
    longest member -- at a median of 19 tokens that is most of the speed."""

    def __init__(self, encodings, labels: Sequence[int]):
        self.encodings = encodings
        self.labels = list(map(int, labels))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> Dict:
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred) -> Dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    s = summarize(labels, preds)
    return {"macro_f1": s["macro_f1"], "accuracy": s["accuracy"],
            "spam_precision": s["spam_precision"],
            "spam_recall": s["spam_recall"]}


def make_trainer(cfg: Dict, train_ds, val_ds, tok, seed: int, class_weights):
    from transformers import (AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer,
                              TrainingArguments)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label={i: n for i, n in enumerate(LABEL_NAMES)},
        label2id={n: i for i, n in enumerate(LABEL_NAMES)},
    )

    args = TrainingArguments(
        output_dir=str(RUN_DIR / cfg["name"]),
        learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=64,
        num_train_epochs=cfg["epochs"],
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=seed,
        data_seed=seed,
        use_cpu=True,              # no GPU here, and the grader has none either
        report_to="none",          # no wandb prompt mid-run
        disable_tqdm=False,
    )

    class WeightedTrainer(Trainer):
        """Cross-entropy with per-class weights.

        Without weights the loss is dominated by the 87.6% ham majority, so
        the cheapest way to lower it is to be cautious about predicting spam.
        Weighting by inverse frequency makes a missed spam message cost what
        a false alarm costs. Whether that trade is worth it is what the
        sweep measures.
        """

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, labels,
                weight=class_weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    cls = WeightedTrainer if cfg["weighted"] else Trainer
    return cls(model=model, args=args, train_dataset=train_ds,
               eval_dataset=val_ds, tokenizer=tok,
               data_collator=DataCollatorWithPadding(tok),
               compute_metrics=compute_metrics)


def spam_probs(trainer, ds) -> np.ndarray:
    logits = trainer.predict(ds).predictions
    return torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()


def best_threshold(y_true: Sequence[int],
                   probs: Sequence[float]) -> Tuple[float, float]:
    """Threshold maximising macro-F1, ties broken toward 0.5."""
    best_t, best_f1 = 0.5, -1.0
    for t in THRESHOLD_GRID:
        f1 = macro_f1(y_true, (np.asarray(probs) >= t).astype(int))
        if f1 > best_f1 + 1e-12 or (
                abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def insert_experiment(client, row: Dict) -> int:
    from postgrest.exceptions import APIError

    try:
        res = client.table("experiments").insert(row).execute()
    except APIError:
        row = dict(row, headline_metric=row["macro_f1"])
        res = client.table("experiments").insert(row).execute()
    return int(res.data[0]["id"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune DistilBERT on SMS spam")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="",
                    help="comma-separated config names to run")
    ap.add_argument("--keep-all", action="store_true",
                    help="keep every checkpoint (~265 MB each)")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_KEY"])

    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    torch.manual_seed(args.seed)

    tr_texts, tr_labels = fetch_split(client, "train")
    va_texts, va_labels = fetch_split(client, "validation")
    te_texts, te_labels = fetch_split(client, "test")
    print(f"train {len(tr_texts):,}   validation {len(va_texts):,}   "
          f"test {len(te_texts):,}")
    print(f"base model {BASE_MODEL}   max_length {MAX_LENGTH}   "
          f"seed {args.seed}")
    print(f"floor      macro-F1 {macro_f1(te_labels, [0] * len(te_labels)):.4f}\n")

    tok = tokenizer()
    from shared.corpus import encode
    train_ds = SpamDataset(encode(tok, tr_texts), tr_labels)
    val_ds = SpamDataset(encode(tok, va_texts), va_labels)
    test_ds = SpamDataset(encode(tok, te_texts), te_labels)

    counts = np.bincount(tr_labels, minlength=2).astype(float)
    class_weights = torch.tensor(counts.sum() / (2.0 * counts),
                                 dtype=torch.float)
    print(f"class weights (for the weighted run): "
          f"ham {class_weights[0]:.3f}  spam {class_weights[1]:.3f}\n")

    wanted = [c["name"] for c in CONFIGS]
    if args.only:
        wanted = [n.strip() for n in args.only.split(",")]
    configs = [c for c in CONFIGS if c["name"] in wanted]

    RUN_DIR.mkdir(exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)
    ARTIFACT_DIR.mkdir(exist_ok=True)

    results: List[Dict] = []
    for cfg in configs:
        print("=" * 68)
        print(f"training {cfg['name']}  lr={cfg['lr']:.0e}  "
              f"bs={cfg['batch_size']}  epochs={cfg['epochs']}  "
              f"weighted={cfg['weighted']}")
        print("=" * 68)

        t0 = time.time()
        trainer = make_trainer(cfg, train_ds, val_ds, tok, args.seed,
                               class_weights)
        trainer.train()
        duration = time.time() - t0

        # Validation: the selection signal. Test is not touched here.
        val_probs = spam_probs(trainer, val_ds)
        val_argmax = summarize(va_labels, (val_probs >= 0.5).astype(int))
        t_best, f1_tuned = best_threshold(va_labels, val_probs)

        ckpt = CKPT_DIR / cfg["name"]
        if ckpt.exists():
            shutil.rmtree(ckpt)
        trainer.save_model(str(ckpt))
        tok.save_pretrained(str(ckpt))

        # Trainer's own log history goes in the repo, as the brief requires.
        log_path = RUN_DIR / f"{cfg['name']}_log.json"
        log_path.write_text(json.dumps(trainer.state.log_history, indent=2))

        print(f"\n  validation macro-F1 @argmax {val_argmax['macro_f1']:.4f}"
              f"   @t={t_best:.2f} {f1_tuned:.4f}")
        print(f"  spam P {val_argmax['spam_precision']:.3f}   "
              f"spam R {val_argmax['spam_recall']:.3f}   "
              f"{duration / 60:.1f} min")
        print(f"  checkpoint {ckpt}   log {log_path}")

        results.append({**cfg, "duration": duration,
                        "val_macro_f1": val_argmax["macro_f1"],
                        "val_macro_f1_tuned": f1_tuned,
                        "threshold": t_best,
                        "val": val_argmax, "checkpoint": str(ckpt)})

        if not args.no_write:
            lo, hi = bootstrap_ci(va_labels, (val_probs >= 0.5).astype(int))
            exp_id = insert_experiment(client, {
                "name": f"finetune_{cfg['name']}",
                "base_model": BASE_MODEL,
                "lr": cfg["lr"],
                "batch_size": cfg["batch_size"],
                "epochs": cfg["epochs"],
                "headline_metric": "macro_f1",
                "duration_seconds": round(duration, 2),
                "seed": args.seed,
                "max_length": MAX_LENGTH,
                "accuracy": val_argmax["accuracy"],
                "macro_f1": val_argmax["macro_f1"],
                "spam_precision": val_argmax["spam_precision"],
                "spam_recall": val_argmax["spam_recall"],
                "ci_low": lo, "ci_high": hi,
                "n_train": len(tr_texts),
                "n_test": len(va_texts),
                "confusion": val_argmax["confusion"],
                "checkpoint_path": str(ckpt),
                "quantized": False,
                "notes": (f"sweep run, metrics on VALIDATION (not test); "
                          f"weighted_loss={cfg['weighted']}; "
                          f"validation-tuned threshold {t_best:.2f} -> "
                          f"macro-F1 {f1_tuned:.4f}"),
            })
            print(f"  experiments row id={exp_id}")

    # ---- selection, on validation ----------------------------------------
    print("\n" + "=" * 68)
    print(f"{'config':<18}{'val F1':>9}{'val F1*':>9}{'t*':>6}"
          f"{'spam P':>9}{'spam R':>9}{'min':>7}")
    for r in results:
        print(f"{r['name']:<18}{r['val_macro_f1']:>9.4f}"
              f"{r['val_macro_f1_tuned']:>9.4f}{r['threshold']:>6.2f}"
              f"{r['val']['spam_precision']:>9.3f}"
              f"{r['val']['spam_recall']:>9.3f}{r['duration'] / 60:>7.1f}")

    best = max(results, key=lambda r: r["val_macro_f1_tuned"])
    print(f"\nselected {best['name']} on validation "
          f"(macro-F1 {best['val_macro_f1_tuned']:.4f} @ t={best['threshold']:.2f})")

    # ---- the one scoring run on test -------------------------------------
    from transformers import (AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer,
                              TrainingArguments)

    model = AutoModelForSequenceClassification.from_pretrained(best["checkpoint"])
    scorer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=str(RUN_DIR / "_score"),
                               per_device_eval_batch_size=64,
                               use_cpu=True, report_to="none"),
        tokenizer=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics)

    t0 = time.time()
    test_probs = spam_probs(scorer, test_ds)
    infer_seconds = time.time() - t0

    preds_argmax = (test_probs >= 0.5).astype(int)
    preds_tuned = (test_probs >= best["threshold"]).astype(int)
    s_argmax = summarize(te_labels, preds_argmax)
    s = summarize(te_labels, preds_tuned)
    ci_low, ci_high = bootstrap_ci(te_labels, preds_tuned)

    print("\ntest results")
    print(f"  macro-F1 @argmax      {s_argmax['macro_f1']:.4f}")
    print(f"  macro-F1 @t={best['threshold']:.2f}      {s['macro_f1']:.4f}  "
          f"95% CI [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"  accuracy              {s['accuracy']:.4f}")
    print(f"  spam precision        {s['spam_precision']:.3f}")
    print(f"  spam recall           {s['spam_recall']:.3f}")
    print(f"  inference             {1000 * infer_seconds / len(te_texts):.1f} "
          f"ms/message (one forward pass, batched)")

    cm = s["confusion"]
    print("\n  confusion         pred ham  pred spam")
    for i, name in enumerate(LABEL_NAMES):
        print(f"    true {name:<5}{cm[i][0]:>12}{cm[i][1]:>11}")

    # ---- paired comparison against the zero-shot baseline ----------------
    base_path = ARTIFACT_DIR / "baseline_test_preds.json"
    if base_path.exists():
        base = json.loads(base_path.read_text())
        if list(map(int, base["y_true"])) != list(map(int, te_labels)):
            print("\n  !! baseline predictions are not row-aligned with this "
                  "test split -- rerun src.baseline before comparing")
        else:
            d = paired_bootstrap_delta(te_labels, preds_tuned, base["y_pred"])
            print(f"\n  vs zero-shot baseline ({base['phrasing']['name']} "
                  f"@ t={base['threshold']:.2f})")
            print(f"    baseline macro-F1   {base['metrics']['macro_f1']:.4f}")
            print(f"    fine-tuned macro-F1 {s['macro_f1']:.4f}")
            print(f"    paired delta        {d['delta']:+.4f}  "
                  f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
            print(f"    CI excludes zero    {d['excludes_zero']}")
            disagree = int((np.asarray(preds_tuned) !=
                            np.asarray(base["y_pred"])).sum())
            print(f"    rows they disagree on {disagree} of {len(te_labels)}")

    (ARTIFACT_DIR / "finetuned_test_preds.json").write_text(json.dumps({
        "config": {k: best[k] for k in
                   ("name", "lr", "batch_size", "epochs", "weighted")},
        "checkpoint": best["checkpoint"], "threshold": best["threshold"],
        "split": "test", "n": len(te_texts),
        "y_true": list(map(int, te_labels)),
        "y_pred": preds_tuned.tolist(),
        "y_pred_argmax": preds_argmax.tolist(),
        "spam_prob": test_probs.tolist(),
        "metrics": {k: v for k, v in s.items() if k != "per_class"},
        "metrics_argmax": {k: v for k, v in s_argmax.items()
                           if k != "per_class"},
        "ci": [ci_low, ci_high],
        "sweep": [{k: r[k] for k in
                   ("name", "lr", "batch_size", "epochs", "weighted",
                    "val_macro_f1", "val_macro_f1_tuned", "threshold",
                    "duration")} for r in results],
    }, indent=2))

    # The serving checkpoint lives at a stable path the API can rely on.
    final = CKPT_DIR / "best"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(best["checkpoint"], final)
    print(f"\nserving checkpoint -> {final}")

    if not args.keep_all:
        for r in results:
            if r["checkpoint"] != best["checkpoint"]:
                shutil.rmtree(r["checkpoint"], ignore_errors=True)
        print("removed non-winning checkpoints (--keep-all to retain)")

    if not args.no_write:
        exp_id = insert_experiment(client, {
            "name": f"finetune_best_{best['name']}",
            "base_model": BASE_MODEL,
            "lr": best["lr"], "batch_size": best["batch_size"],
            "epochs": best["epochs"],
            "headline_metric": "macro_f1",
            "duration_seconds": round(best["duration"], 2),
            "seed": args.seed, "max_length": MAX_LENGTH,
            "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
            "spam_precision": s["spam_precision"],
            "spam_recall": s["spam_recall"],
            "ci_low": ci_low, "ci_high": ci_high,
            "n_train": len(tr_texts), "n_test": s["n"],
            "confusion": cm, "checkpoint_path": str(final),
            "quantized": False,
            "notes": (f"HEADLINE: winner of a {len(results)}-config sweep, "
                      f"selected on validation, scored once on TEST; "
                      f"threshold {best['threshold']:.2f}; "
                      f"argmax macro-F1 {s_argmax['macro_f1']:.4f}; "
                      f"{1000 * infer_seconds / len(te_texts):.1f} ms/message"),
        })
        print(f"headline experiments row id={exp_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())