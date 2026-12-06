# FineTuneFleet

**CST-435 — Product 6**
A fine-tuned DistilBERT SMS spam classifier, measured against a zero-shot baseline, served from a 512 MB box.

---

## Deliverables

| | |
|---|---|
| **GitHub** | https://github.com/SamRuata/fine-tune-fleet |
| **Render (API)** | https://fine-tune-fleet.onrender.com — interactive docs at [`/docs`](https://fine-tune-fleet.onrender.com/docs) |
| **Supabase project reference** | `krtzvhgmduagjwgohlyn` |
| **Published model + model card** | https://huggingface.co/Imoutocon/finetunefleet-sms-spam |
| **Product presentation (video)** | *[PASTE VIDEO LINK HERE]* |
| **Engineering report** | [below, in this README](#engineering-report) |

---

## The pitch

Every messaging platform has to answer one question millions of times a day: is this message worth delivering? The cheap answer is to ask a large pre-trained model nicely — no training data, no labelling budget, working this afternoon. The expensive answer is to fine-tune on your own labelled corpus.

FineTuneFleet measures the gap between those two answers on the same data, with the same metric, and with confidence intervals on the difference. It then quantizes the winner down to something a free-tier container can actually hold, and measures what that costs too.

The short version: **fine-tuning was worth +0.3142 macro-F1** over a carefully-tuned zero-shot baseline, a difference whose 95% confidence interval excludes zero by a wide margin. The long version is the rest of this document, including the parts where the obvious approach failed.

---

## Architecture

Three tiers, each doing one thing.

```
                      ┌─────────────────────────────┐
                      │   Hugging Face Hub          │
                      │   Imoutocon/                │
                      │   finetunefleet-sms-spam    │
                      │                             │
                      │   • model.safetensors fp32  │
                      │   • best_int8.pt   139 MB   │
                      │   • serving.json (threshold)│
                      └──────────────┬──────────────┘
                                     │  weights fetched at cold start
                                     ▼
┌──────────────┐  HTTPS   ┌──────────────────────────┐  service_role  ┌──────────────┐
│   Client     │─────────▶│  FastAPI on Render       │───────────────▶│  Supabase    │
│  /docs,      │◀─────────│  0.1 CPU · 512 MB        │◀───────────────│  Postgres    │
│  curl, UI    │   JSON   │                          │    rows        │              │
└──────────────┘          │  /predict                │                │  documents   │
                          │  /predict_zero_shot      │                │  experiments │
                          │  /experiments            │                │  predictions │
                          │  /healthz /version       │                │              │
                          │  /metrics                │                │  RLS on all  │
                          └──────────────────────────┘                └──────────────┘
                                     ▲
                                     │ offline, on a machine with memory
                          ┌──────────┴───────────────┐
                          │  db/load.py              │  corpus → Supabase
                          │  src/baseline.py         │  zero-shot → experiments
                          │  src/finetune.py         │  4-config sweep → experiments
                          │  src/quantize.py         │  int8 → experiments
                          │  src/publish_model.py    │  → Hugging Face Hub
                          └──────────────────────────┘
```

The training scripts never run on Render. They write their results to `experiments`, the API reads weights from the Hub, and the two meet only through the database and the model repo. That separation is what lets a 512 MB container serve a model that took 65 minutes of CPU to produce.

### Why the weights live on the Hub

The float32 checkpoint is 268 MB and the int8 artifact is 139 MB. GitHub rejects any file over 100 MB, so neither can live in the repo Render clones. Publishing to the Hub solves the hosting problem and produces the model card as a side effect.

---

## Pre-training objectives, and what they are good for

Three objectives dominate modern NLP, and they are not interchangeable. The choice of base model is really a choice of objective.

| | **Masked LM** (BERT, DistilBERT) | **Causal LM** (GPT-2) | **Span corruption** (T5) |
|---|---|---|---|
| Training signal | Predict masked tokens from both sides | Predict next token from the left only | Reconstruct dropped spans as text |
| Context | Bidirectional | Left-to-right | Bidirectional encoder, causal decoder |
| Native output | A representation per token | A continuation | A text string |
| Classification | **Strong** — add a head over `[CLS]` | Weak — must read a label off a generation | Workable — generate the label as text |
| Generation | Not possible | **Strong** | **Strong** |
| Extraction / QA | Strong | Moderate | Strong |
| Inference cost for a 2-class decision | 1 forward pass | 1 pass + decoding | 1 pass + decoding |

**Why DistilBERT here.** Spam detection is a whole-sequence judgement, and the evidence is scattered: "WINNER" at the start and a premium-rate number at the end are jointly decisive. A bidirectional encoder sees both when encoding either. A causal model, reading left to right, has not seen the phone number when it encodes "WINNER". And the output we need is one bit, not a sentence, so a classification head on a pooled representation is the shape that fits. Distillation then buys roughly 40% fewer parameters than BERT-base at a small accuracy cost — which matters when the deployment target has 512 MB.

### When zero-shot beats fine-tuning

Fine-tuning won decisively here, but the honest generalisation is narrower than "fine-tuning wins." It wins **when you have enough in-distribution labels and the label set is stable.** Zero-shot is the better choice when:

- **There are no labels yet.** This project consumed 3,611 labelled messages. Zero-shot needed none and was running in minutes, at macro-F1 0.6624 — not good enough to ship, good enough to triage while labels are collected.
- **The label set changes often.** Adding a class to a fine-tuned model means retraining and revalidating. Adding one to a zero-shot classifier means writing a sentence.
- **Volume is low.** 65 minutes of CPU training plus the engineering around it is not recovered by better accuracy on a few hundred messages a month.
- **The distribution will shift away from your training data.** This corpus predates app-based messaging. A model fine-tuned on it has learned 2000s-era UK SMS spam specifically; a zero-shot model's notion of "advertising" is more general and degrades more gracefully.
- **Each decision is reviewed by a human.** When precision matters less than never silently missing a case, a cheap recall-oriented filter in front of a person is often enough.

The clean statement of the trade: zero-shot buys **time**, fine-tuning buys **accuracy**, and this project measured the exchange rate at **+0.3142 macro-F1 for 65 minutes of CPU and 3,611 labels.**

---

## Dataset card

**Source.** UCI SMS Spam Collection (`ucirvine/sms_spam`), 5,574 English SMS messages labelled ham or spam.

**Cleaning**, in `db/load.py`:

| step | count |
|---|---|
| raw rows | 5,574 |
| empty dropped | 0 |
| **duplicates dropped** | **414** |
| label conflicts | 0 |
| kept | 5,160 |

**Deduplication happens before splitting, and this is the most consequential decision in the data pipeline.** 414 duplicates is 7.4% of the corpus. In a naive random split, each repeated message has roughly a 15% chance of landing in test while its twin sits in train — about **60 of the 776 test messages would have been text the model had already memorised**, inflating every score for free. The loader asserts that no message appears in two splits and aborts if one does; the check reports **0**.

**Class balance.** 642 spam / 4,518 ham — **12.4% spam.** This is why macro-F1 is the headline metric and accuracy is not: predicting "ham" for everything is **87.6% accurate** and scores **0.4667 macro-F1**. That floor is printed by every script in this repo.

**Splits**, stratified by label, seed 42:

| split | rows | spam | spam % |
|---|---|---|---|
| train | 3,611 | 449 | 12.4% |
| validation | 773 | 96 | 12.4% |
| test | 776 | 97 | 12.5% |

**Sequence length.** Measured with the DistilBERT tokenizer, including special tokens:

| p50 | p90 | p95 | p99 | max |
|---|---|---|---|---|
| 19 | 48 | 54 | 76 | 238 |

`max_length = 64` truncates 79 messages (1.5%). Doubling to 128 would rescue 72 of them and roughly double training time. The choice is measured, not guessed.

**Known limitations.** The corpus is English, SMS-specific, and over a decade old. It predates app-based messaging, and its spam reflects UK premium-rate scams of that era. A model trained on it should not be expected to generalise to modern phishing, to email, or to other languages.

---

## Results

### The zero-shot baseline, and why the first attempt was thrown out

Baseline model: `typeform/distilbert-base-uncased-mnli`, used as an NLI zero-shot classifier. Each candidate label becomes a hypothesis and the model's entailment score becomes the class score. No weights change.

**The first run scored 0.4078 macro-F1 — below the 0.4667 do-nothing floor.** It flagged 412 of 679 ham messages as spam.

That result was not usable, and not because the model was incompetent. `argmax` over two entailment scores implicitly assumes the two classes are equally likely. Spam is 12.4% of this corpus. The decision rule was wrong, not the model.

Zero-shot has **two** free parameters even with no training — the label phrasing and the decision threshold — and the second run tuned both on validation, then scored once on test:

| phrasing | ROC-AUC | macro-F1 @0.5 | best t | macro-F1 @ best |
|---|---|---|---|---|
| terse | 0.517 | 0.4126 | 0.87 | 0.5031 |
| descriptive | 0.727 | 0.1848 | 0.80 | 0.5870 |
| **intent** | 0.710 | 0.4315 | **0.70** | **0.6527** |

Two findings worth more than the baseline score itself:

**Calibration was worth +0.2546 macro-F1** — more than six times what changing the prompt bought. On an imbalanced task, moving the cutoff off 0.5 was the single highest-leverage change available.

**Phrasing changed ROC-AUC from 0.517 to 0.727.** `terse` was not badly calibrated, it was *blind*: 0.517 is a coin flip, and no threshold rescues a ranking that carries no signal. For a zero-shot model the prompt is not a setting, it is the feature extractor.

**Final baseline, on test:**

| metric | value |
|---|---|
| macro-F1 | **0.6624** (95% CI 0.6175–0.7058) |
| vs majority-class floor | +0.1957 |
| macro-F1 at argmax | 0.4078 |
| ROC-AUC | 0.7099 |
| accuracy | 0.8363 |
| spam precision / recall | 0.377 / 0.474 |
| latency | 49 ms/message (2 forward passes) |

| | pred ham | pred spam |
|---|---|---|
| **true ham** | 603 | 76 |
| **true spam** | 51 | 46 |

**Did the validation-chosen threshold generalise?** The best possible threshold on test was 0.73 scoring 0.6698; we used 0.70 and scored 0.6624. A **0.0073 gap** — the selection was not fitting noise.

### Fine-tuning sweep

Four configurations, each seeded (42), each writing its own `experiments` row. Selection on validation; the winner scored once on test. Class weights for the weighted run: ham 0.571, spam 4.021.

| config | lr | batch | epochs | weighted loss | val macro-F1 | val, tuned t | t\* | spam P | spam R | minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| `lr3e5_bs16_e3` | 3e-5 | 16 | 3 | no | 0.9756 | **0.9849** | 0.17 | 0.989 | 0.927 | 16.6 |
| `lr5e5_bs32_e3` | 5e-5 | 32 | 3 | no | 0.9729 | 0.9762 | 0.09 | 0.968 | 0.938 | 14.3 |
| `lr2e5_bs16_e4` | 2e-5 | 16 | 4 | no | 0.9731 | 0.9762 | 0.28 | 0.958 | 0.948 | 19.6 |
| `lr3e5_bs16_e3_w` | 3e-5 | 16 | 3 | **yes** | **0.9848** | 0.9848 | 0.50 | **1.000** | 0.948 | 14.7 |

**A tie we are not going to pretend was a decision.** The top two are separated by **0.0001 macro-F1** on 773 validation rows. That is noise. The automated rule picked `lr3e5_bs16_e3`; the class-weighted run reached the same score at an uncalibrated t=0.50 with spam precision 1.000, and is arguably the better production choice for being naturally calibrated. We report the tie rather than narrate a winner.

**Winner on test:**

| metric | value |
|---|---|
| macro-F1 @ t=0.17 | **0.9766** (95% CI 0.9595–0.9911) |
| macro-F1 at argmax | 0.9764 |
| accuracy | 0.9897 |
| spam precision / recall | 0.949 / 0.969 |
| latency | 27.7 ms/message (1 forward pass, batched) |

| | pred ham | pred spam |
|---|---|---|
| **true ham** | 674 | 5 |
| **true spam** | 3 | 94 |

Eight errors in 776 messages.

### The comparison, done properly

Two independently computed macro-F1 numbers cannot tell you whether a gap is real. A **paired bootstrap** resamples both models over the *same* test rows, so the shared difficulty of those rows cancels and what remains is the difference between the models.

| | macro-F1 |
|---|---|
| zero-shot baseline (`intent` @ t=0.70) | 0.6624 |
| fine-tuned DistilBERT | 0.9766 |
| **paired Δ** | **+0.3142**, 95% CI **[+0.2689, +0.3607]** |
| CI excludes zero | **yes** |
| rows they disagree on | 129 of 776 |

**The sharpest contrast in the whole project:** threshold calibration was worth **+0.2546** to the zero-shot model and **+0.0002** to the fine-tuned one (0.9764 → 0.9766). A model that never saw the label distribution needs its decision rule corrected by hand for a 12.4% prior. A model that trained on 3,611 labelled messages learned the prior, and there was nothing left for the cutoff to fix.

### int8 dynamic quantization

Not an optimisation exercise — the deployment depends on it.

| | fp32 | int8 | change |
|---|---|---|---|
| weights on disk | 267.8 MB | 138.7 MB | −129.1 MB |
| macro-F1 | 0.9766 | 0.9795 | +0.0028 |
| accuracy | 0.9897 | 0.9910 | +0.0013 |
| spam precision | 0.9495 | 0.9592 | +0.0097 |
| spam recall | 0.9691 | 0.9691 | 0.0000 |
| latency p50 (single message) | 19.0 ms | 17.9 ms | −1.1 ms |
| latency p95 | 29.5 ms | 27.3 ms | −2.2 ms |

**int8 did not improve accuracy.** The paired delta is −0.0028 with a 95% CI of [−0.0095, +0.0000], and exactly **one row of 776** changed — a single ham message that went from false alarm to correct. That is a coin landing. The defensible claim is *no measurable accuracy cost*, and nothing stronger.

**The compression is 1.93×, not 4×**, and the arithmetic says why. `quantize_dynamic` converts Linear layers only. Of 66,955,010 parameters, roughly 43.5M are in Linear layers and 23.4M are the embedding matrix. 43.5M at one byte plus 23.4M at four bytes is ≈137 MB, against the 138.7 MB measured. A third of the model stayed float32 because embeddings are not covered.

### Deployed performance

| | local (laptop CPU) | Render free tier |
|---|---|---|
| cold start — model acquisition | — | **27,717 ms** |
| first inference after load | — | 523.6 ms |
| warm inference p50 | 17.9 ms | **46.7 ms** |
| hardware | multi-core CPU | 0.1 CPU, 512 MB |

**`load_ms` and `latency_ms` are separate fields in every response, deliberately.** 27.7 seconds of that cold start is downloading 139 MB from the Hub and has nothing to do with how fast the model is. A service that reported a single number would look 600× slower than it is. The free tier has no persistent disk, so that download repeats on every cold start.

---

## Model card

Full card on the Hub: https://huggingface.co/Imoutocon/finetunefleet-sms-spam

**Base model** `distilbert-base-uncased` · **Parameters** 66,955,010 · **max_length** 64 · **Decision threshold** 0.17, selected on validation · **Served as** int8 dynamic quantization

**Intended use.** Binary classification of short English SMS messages. A coursework demonstration, not a production filter.

**Not intended for.** Email or any text much longer than an SMS; languages other than English; modern app-based messaging or current phishing patterns; any decision affecting a person without review.

**Known failure modes.** At the operating point above it falsely flags roughly 1 in 135 ordinary messages and misses roughly 1 in 32 spam messages. The corpus is over a decade old, so performance on contemporary spam is unmeasured and should be assumed worse.

---

## Privacy

**No submitted message text is ever stored.** The `predictions` table records a SHA-256 hash of the message, its character count, the model's output and confidence, the latency, the environment, and the `experiments` row that served it. The hash lets us notice a repeated submission without being able to reconstruct what was sent.

This is enforced by `tests/test_privacy.py`, which submits a message containing distinctive strings and asserts that none of them appear in any value of the logged row, and that the row's columns are exactly the expected set. A future change that adds a convenient `"text"` field fails the build.

**Database access is two independent gates.** Postgres checks table privileges *before* it consults any row-level policy, and both must pass:

- `service_role` — full access to all three tables. Lives only in the local `.env` and Render's environment variables. Never in a browser.
- `anon` — `SELECT` on `experiments` only. Deliberately has no grant on `documents` (the corpus is not public) or `predictions` (even hashed, the request log is not public).
- `authenticated` — nothing. The role exists but this product has no end-user accounts, so a future mistake that authenticates a user still grants no data access.

`002_grants.sql` states these explicitly rather than relying on project defaults, after a deployment where those defaults did not apply and every role — `service_role` included — was refused at the privilege check before RLS was ever reached.

---

## API

Base URL: https://fine-tune-fleet.onrender.com

| endpoint | purpose |
|---|---|
| `POST /predict` | Classify a message with the fine-tuned model |
| `POST /predict_zero_shot` | The baseline, where memory allows — **503 on Render**, see below |
| `GET /experiments` | The leaderboard: every run, baseline included |
| `GET /healthz` | Liveness; touches neither model nor database |
| `GET /version` | What is actually being served, including which load path won |
| `GET /metrics` | In-process counters and latency percentiles |

```bash
curl -X POST https://fine-tune-fleet.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "WINNER!! You have been selected to receive a 900 prize reward! Call 09061701461 now."}'
```

```json
{
  "label": "spam", "label_id": 1,
  "spam_probability": 0.9982567429542542,
  "confidence": 0.9982567429542542,
  "threshold": 0.17,
  "model": "Imoutocon/finetunefleet-sms-spam",
  "quantized": true,
  "latency_ms": 46.7, "load_ms": 0.0, "cold_start": false,
  "environment": "render"
}
```

### A documented substitution: `/predict_zero_shot` is disabled on Render

The NLI baseline needs ~268 MB of float32 weights. The fine-tuned model holds 139 MB. Together with the torch runtime they do not fit in 512 MB. Rather than hide the endpoint, it returns a 503 that names the constraint and points at `/experiments`, where the baseline's measured results are recorded from the run on hardware that could hold it. `ENABLE_ZERO_SHOT=1` serves it anywhere with the memory, and that is the configuration used locally.

---

## Reproducing

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements-dev.txt

# .env needs SUPABASE_URL, SUPABASE_SERVICE_KEY, HF_TOKEN, HF_REPO_ID
psql  # or the Supabase SQL editor: run db/migrations/*.sql in order

python -m db.load              # corpus -> Supabase, with the leakage assertion
python -m src.baseline         # zero-shot, phrasing x threshold on validation
python -m src.finetune         # 4-config sweep, ~65 min on CPU
python -m src.quantize         # int8 comparison
python -m src.publish_model    # weights + model card -> Hugging Face Hub
python -m src.publish_int8     # pre-quantized artifact -> Hub

pytest -q                      # 33 tests, no credentials required
```

Trainer logs for every run are in `runs/*_log.json`. Per-row predictions for both models are in `artifacts/*.json` and are what the regression tests assert against.

### Tests

33 tests, 2 skipped by default. CI runs on every push via GitHub Actions and needs no secrets — anything touching the live database skips, which is itself a check that the suite does not depend on credentials.

- `test_metrics.py` — the hand-written metric implementations against cases computed by hand, including that macro-F1 punishes the degenerate always-ham model and that precision and recall are not swapped
- `test_privacy.py` — the invariant above
- `test_api.py` — schemas, validation, the 503 explaining itself, cold start reported once, and **a simulated Supabase outage that must not fail a prediction**
- `test_results.py` — regression guards on the measured results: fine-tuning still beats the baseline, the paired CI still excludes zero, quantization still costs nothing measurable, the sweep still has ≥3 genuinely distinct configurations
- `test_model.py` — real-weights smoke test, skipped unless `RUN_MODEL_TESTS=1`

---

## Engineering report

### Decision justification

The central design question was not which model to fine-tune but what would make the comparison *mean* anything. A fine-tuned model beating an off-the-shelf one is not a finding; it is the expected outcome, and it is trivially arranged by handicapping the baseline. Three decisions were made to prevent that.

First, the baseline was tuned. The initial zero-shot run scored 0.4078 macro-F1, below the 0.4667 floor of a rule that never predicts spam. Shipping that as the comparison would have been dishonest, because the cause was identifiable: `argmax` over two entailment scores assumes balanced classes, and this corpus is 12.4% spam. Sweeping the label phrasing and the decision threshold on validation lifted the baseline to 0.6624. The fine-tuned model then had to beat a real opponent, and the reported +0.3142 advantage survived that.

Second, every selection happened on validation and the test split was touched once per model. Both the baseline's phrasing and threshold, and the fine-tuned model's configuration and threshold, were chosen on the 773-row validation split. The honesty check matters: the best possible threshold on test was 0.73 against the 0.70 chosen on validation, a 0.0073 difference, so the selection procedure was not fitting noise.

Third, the difference is reported as an interval from a paired bootstrap rather than a point estimate. Resampling both models over the same rows cancels the shared difficulty of those rows. The 95% CI of [+0.2689, +0.3607] excludes zero, so the advantage is distinguishable from sampling variation in a 776-row test set.

Two decisions were made before any modelling. Deduplicating the corpus before splitting removed 414 messages; without it, roughly 60 of the 776 test messages would have been text the model had memorised, about 8% of the test set scored for free. And `max_length` was set from the measured token distribution — p95 is 54 — rather than the conventional 128, truncating 1.5% of messages and halving training time.

The deployment forced two substitutions, both documented rather than hidden. In-process quantization was the original plan and does not work on 512 MB: `quantize_dynamic` holds the float32 and int8 modules simultaneously, peaking near 407 MB before the runtime is counted, and the worker was OOM-killed mid-request. Conversion moved offline and the service downloads the finished artifact. And `/predict_zero_shot` is disabled on Render because two 268 MB models cannot coexist there; it returns a 503 naming the constraint and pointing at the recorded measurements.

The areas where this project is weakest are known. The top two configurations differ by 0.0001 macro-F1 — noise — and the automated rule picked one; a second seed per configuration would have resolved it and was not run. The test set is 776 rows, which is why the confidence interval is ±0.016 wide. And every number here comes from a corpus over a decade old, so the deployed model's performance on contemporary spam is genuinely unknown rather than merely unmeasured.

### Ethical reflection

A spam classifier is a system that decides, without asking, which messages a person never sees. At the chosen operating point this one falsely flags about 1 in 135 ordinary messages. On a platform handling a million messages a day, that is thousands of real conversations interrupted — appointment reminders, messages from people who write in a promotional register, anything whose vocabulary resembles the training data's idea of spam. The error is invisible to the person harmed by it, which is precisely what makes it serious: a false negative is an annoyance the user can see and dismiss, while a false positive is a message that simply never arrived.

That asymmetry shaped two choices. The threshold was selected to maximise macro-F1, which weights both classes equally rather than optimising the majority class; and precision and recall are reported separately throughout, because a single headline number conceals which kind of error the model prefers to make.

The privacy design follows the same logic. The service never stores message text — only a SHA-256 hash and a character count — and a test enforces it rather than a promise in documentation. The temptation to log raw text "for debugging" is real and is exactly how corpora of private messages come to exist. Hashing keeps the operationally useful property, noticing repeats, while discarding the content. The database grants are stated explicitly for the same reason: the `anon` key that a public client would carry can read the leaderboard and nothing else, by privilege and by policy, two independent gates.

There is a disclosure obligation too. This model is 97.7% macro-F1 on a 2000s-era UK SMS corpus. Presenting that number without the dataset's age and provenance would be a true statement used to create a false impression, so the model card names the limitation first and the metric second.

### Worldview reflection

*"Do not withhold good from those to whom it is due, when it is in your power to act."* — Proverbs 3:27

The verse is usually read as a charge against inaction, and in engineering the most common way to withhold good is not refusing to build but building carelessly and reporting generously. Several moments in this project were opportunities to do exactly that. The first baseline could have been left at 0.4078, making the fine-tuned model look heroic. The int8 comparison came back +0.0028 in favour of quantization and could have been written up as an improvement rather than the single flipped row it actually was. The 27.7-second cold start could have been folded into one latency number. The 0.0001 tie between the top two configurations could have been narrated as a decision.

Each of those would have produced a more impressive document and a less truthful one. The good that is due to a reader of this report is an accurate picture of what was measured and how much confidence it supports — and it was within my power to give that, which by this verse is the whole of the obligation.

It applies downstream as well. The people whose messages this system would judge are owed a filter that does not quietly discard their mail, documentation that admits the corpus is a decade stale, and a service that does not retain what they wrote. None of those were required by the rubric. All of them were within the power of this project to act on, which is the point.



---

## Contributions

**Lal Ruata** — sole contributor. Dataset pipeline and leakage controls, zero-shot baseline and its calibration analysis, fine-tuning sweep, quantization study, FastAPI service and deployment, Supabase schema and access controls, test suite and CI, documentation, and the recorded presentation.