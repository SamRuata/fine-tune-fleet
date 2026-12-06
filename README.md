# FineTuneFleet

**CST-435 — Product 6**
A fine-tuned DistilBERT SMS spam classifier, measured against a zero-shot baseline, with both served from a single 512 MB container.

---

## Deliverables

| | |
|---|---|
| **GitHub** | https://github.com/SamRuata/fine-tune-fleet |
| **Render (API)** | https://fine-tune-fleet.onrender.com — interactive docs at [`/docs`](https://fine-tune-fleet.onrender.com/docs) |
| **Supabase project reference** | `krtzvhgmduagjwgohlyn` |
| **Published model + model card** | https://huggingface.co/Imoutocon/finetunefleet-sms-spam |
| **Product presentation (video)** | https://youtu.be/J-EIA4m8yHw |
| **Engineering report** | [below, in this README](#engineering-report) |

---

## The pitch

**Saguaro Telecom** is a regional mobile virtual network operator with 120,000 subscribers, carrying roughly **54 million inbound SMS a month**. Like every messaging platform, it has to answer one question millions of times a day: is this message worth delivering?

The cheap answer is to ask a large pre-trained model nicely — no labels, no training budget, working this afternoon. The expensive answer is to fine-tune a small model on your own labelled corpus. The third answer, increasingly the default, is to send every message to a frontier API and pay per token.

FineTuneFleet measures all three on the same data with the same metric and puts confidence intervals on the differences. Then it quantizes the winner down to something a free-tier container actually holds, and measures what *that* costs too.

The short version: **fine-tuning was worth +0.3142 macro-F1** over a carefully tuned zero-shot baseline, a 95% confidence interval that excludes zero by a wide margin — and at Saguaro's volume it is the difference between **349,000 and 5.2 million legitimate messages wrongly blocked every month.** The long version is the rest of this document, including the parts where the obvious approach failed.

---

## Architecture

```
                      ┌─────────────────────────────┐
                      │   Hugging Face Hub          │
                      │   Imoutocon/                │
                      │   finetunefleet-sms-spam    │
                      │                             │
                      │   • model.safetensors fp32  │
                      │   • best_int8.pt      139MB │
                      │   • zero_shot_int8.pt 139MB │
                      │   • serving.json (threshold)│
                      └──────────────┬──────────────┘
                                     │ one model fetched at a time
                                     ▼
┌──────────────┐  HTTPS   ┌──────────────────────────┐ service_role ┌──────────────┐
│   Client     │─────────▶│  FastAPI on Render       │─────────────▶│  Supabase    │
│  /docs,      │◀─────────│  0.1 CPU · 512 MB        │◀─────────────│  Postgres    │
│  curl, UI    │   JSON   │                          │    rows      │              │
└──────────────┘          │  ┌────────────────────┐  │              │  documents   │
                          │  │ ONE-SLOT REGISTRY  │  │              │  experiments │
                          │  │ finetuned ⇄ zero-  │  │              │  predictions │
                          │  │ shot, never both   │  │              │              │
                          │  └────────────────────┘  │              │  RLS on all  │
                          │  /predict                │              │  three       │
                          │  /predict_zero_shot      │              └──────────────┘
                          │  /experiments            │
                          │  /healthz /version       │
                          │  /metrics                │
                          └──────────────────────────┘
                                     ▲
                                     │ offline, on a machine with memory
                          ┌──────────┴───────────────┐
                          │  db/load.py              │ corpus → Supabase
                          │  src/baseline.py         │ zero-shot → experiments
                          │  src/finetune.py         │ 4-config sweep → experiments
                          │  src/quantize.py         │ int8 → experiments
                          │  src/quantize_baseline.py│ int8 baseline → Hub
                          │  src/publish_model.py    │ weights + card → Hub
                          └──────────────────────────┘
```

### Why the three-cloud separation matters *for a fine-tuning workflow specifically*

For a stateless inference service, splitting UI, API and database is ordinary hygiene. For a fine-tuning workflow it does three things that are not optional:

**The training tier cannot run where the serving tier runs.** Training took 65 minutes of CPU and peaked well above 512 MB. If results lived only on the machine that produced them, nothing would be reproducible or auditable. Instead every run writes an `experiments` row, and the service reads that same table to report its own provenance.

**The model registry is a third party on purpose.** Weights are 268 MB float32 and 139 MB int8 — both over GitHub's 100 MB file limit, so the repository Render clones physically cannot contain them. The Hub holds artifacts; Git holds source; Supabase holds results. Each tier can be replaced without touching the other two.

**Predictions join back to the experiment that served them.** `predictions.served_by_experiment_id` is `NOT NULL`. A prediction that cannot name the model which produced it is uninterpretable the moment a second model exists, and in this project there are eight.

---

## Pre-training objectives, and what they are good for

Four objectives dominate modern NLP. The choice of base model is really a choice of objective.

| | **Masked LM** (BERT, DistilBERT) | **Causal LM** (GPT-2) | **Span corruption** (T5) | **Contrastive** (SimCSE, sentence-transformers) |
|---|---|---|---|---|
| Training signal | Predict masked tokens from both sides | Predict next token from the left only | Reconstruct dropped spans as text | Pull similar pairs together, push dissimilar apart |
| Objective form | `max log P(x_masked \| x_visible)` | `max Σ log P(x_t \| x_<t)` | `max log P(span \| corrupted)` | InfoNCE over in-batch negatives |
| Context | Bidirectional | Left-to-right | Bidirectional encoder, causal decoder | Bidirectional, pooled |
| Native output | A representation per token | A continuation | A text string | One vector per sequence |
| **Classification** | **Strong** — head over `[CLS]` | Weak — read a label off a generation | Workable — generate the label as text | **Strong with few labels** — linear probe or kNN |
| Generation | Not possible | **Strong** | **Strong** | Not possible |
| Retrieval / similarity | Moderate | Weak | Moderate | **Strong** |
| Extraction / QA | Strong | Moderate | Strong | Weak |
| Passes for a 2-class decision | 1 | 1 + decoding | 1 + decoding | 1 (+ a cheap classifier) |

**Why DistilBERT here.** Spam detection is a whole-sequence judgement and the evidence is scattered: "WINNER" at the start and a premium-rate number at the end are *jointly* decisive. A bidirectional encoder sees both when encoding either. A causal model, reading left to right, has not seen the phone number when it encodes "WINNER". The output we need is one bit, not a sentence, so a classification head over a pooled representation is the shape that fits. Distillation then buys ~40% fewer parameters than BERT-base at small accuracy cost — which matters when the target has 512 MB.

**The contrastive arm we did not run, and should have.** A sentence-embedding model plus logistic regression would have been a legitimate third point on the curve: one forward pass, a classifier trainable in seconds rather than 16 minutes, and strong performance in the low-label regime where fine-tuning struggles. It is the obvious next experiment and its absence is a real gap in this comparison, not a considered exclusion.

### When zero-shot beats fine-tuning

Fine-tuning won decisively here, but the honest generalisation is narrower than "fine-tuning wins." It wins **when you have enough in-distribution labels and a stable label set.** Zero-shot is the better choice when:

- **There are no labels yet.** This project consumed 3,611 labelled messages. Zero-shot needed none and ran in minutes at macro-F1 0.6624 — not good enough to ship, good enough to triage while labels are collected.
- **The label set changes often.** Adding a class to a fine-tuned model means retraining and revalidating; adding one to a zero-shot classifier means writing a sentence.
- **Volume is low.** 65 minutes of CPU plus the engineering around it is not recovered by better accuracy on a few hundred messages a month.
- **The distribution will shift away from your training data.** This corpus predates app-based messaging. A model fine-tuned on it learned 2000s-era UK SMS spam specifically; a zero-shot model's notion of "advertising" is more general and degrades more gracefully.
- **Every decision gets human review.** When precision matters less than never silently missing a case, a cheap recall-oriented filter in front of a person is often enough.

The clean statement of the trade: **zero-shot buys time, fine-tuning buys accuracy**, and this project measured the exchange rate at **+0.3142 macro-F1 for 65 minutes of CPU and 3,611 labels.**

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

**Deduplication happens before splitting, and it is the most consequential decision in the data pipeline.** 414 duplicates is 7.4% of the corpus. In a naive random split each repeat has roughly a 15% chance of landing in test while its twin sits in train — about **60 of the 776 test messages would have been text the model had already memorised**, inflating every score for free. The loader asserts no message appears in two splits and aborts otherwise; the check reports **0**.

**Class balance.** 642 spam / 4,518 ham — **12.4% spam.** This is why macro-F1 is the headline and accuracy is not: predicting "ham" for everything is **87.6% accurate** and scores **0.4667 macro-F1**. Every script in this repo prints that floor.

**Splits**, stratified by label, seed 42:

| split | rows | spam | spam % |
|---|---|---|---|
| train | 3,611 | 449 | 12.4% |
| validation | 773 | 96 | 12.4% |
| test | 776 | 97 | 12.5% |

**Tokenization.** `distilbert-base-uncased` WordPiece, 30,522-token vocabulary, lowercased. Truncation at 64 tokens; **no padding at tokenize time** — the collator pads each batch to its own longest member, which at a median of 19 tokens is most of the training speed. Measured length distribution, including special tokens:

| p50 | p90 | p95 | p99 | max |
|---|---|---|---|---|
| 19 | 48 | 54 | 76 | 238 |

`max_length = 64` truncates 79 messages (1.5%). Doubling to 128 would rescue 72 of them and roughly double training time. The choice is measured, not conventional.

**Known limitations.** English, SMS-specific, over a decade old. It predates app-based messaging and its spam reflects UK premium-rate scams of that era. Nothing here should be expected to generalise to modern phishing, to email, or to other languages.

---

## Results

### The zero-shot baseline, and why the first attempt was thrown out

Baseline model: `typeform/distilbert-base-uncased-mnli`, used as an NLI zero-shot classifier. Each candidate label becomes a hypothesis; the model's entailment score becomes the class score. No weights change.

**The first run scored 0.4078 macro-F1 — below the 0.4667 do-nothing floor.** It flagged 412 of 679 ham messages as spam.

Unusable, and not because the model was incompetent. `argmax` over two entailment scores implicitly assumes the classes are equally likely. Spam is 12.4% of this corpus. The *decision rule* was wrong, not the model.

Zero-shot has **two** free parameters even with no training — the label phrasing and the decision threshold. The second run tuned both on validation, then scored once on test:

| phrasing | ROC-AUC | macro-F1 @0.5 | best t | macro-F1 @ best |
|---|---|---|---|---|
| terse | 0.517 | 0.4126 | 0.87 | 0.5031 |
| descriptive | 0.727 | 0.1848 | 0.80 | 0.5870 |
| **intent** | 0.710 | 0.4315 | **0.70** | **0.6527** |

Two findings worth more than the baseline score itself:

**Calibration was worth +0.2546 macro-F1** — more than six times what changing the prompt bought. On an imbalanced task, moving the cutoff off 0.5 was the single highest-leverage change available.

**Phrasing changed ROC-AUC from 0.517 to 0.727.** `terse` was not badly calibrated, it was *blind*: 0.517 is a coin flip, and no threshold rescues a ranking carrying no signal. For a zero-shot model the prompt is not a setting, it is the feature extractor.

**Final baseline on test:**

| metric | value |
|---|---|
| macro-F1 | **0.6624** (95% CI 0.6175–0.7058) |
| vs majority-class floor | +0.1957 |
| macro-F1 at argmax | 0.4078 |
| ROC-AUC | 0.7099 |
| accuracy | 0.8363 |
| spam precision / recall | 0.377 / 0.474 |
| latency | 49 ms/message (two forward passes) |

| | pred ham | pred spam |
|---|---|---|
| **true ham** | 603 | 76 |
| **true spam** | 51 | 46 |

**Did the validation-chosen threshold generalise?** The best possible threshold on test was 0.73 scoring 0.6698; we used 0.70 and scored 0.6624. A **0.0073 gap** — the selection was not fitting noise.

### Fine-tuning sweep

Four configurations, each seeded (42), each writing its own `experiments` row. Selection on validation; winner scored once on test. Class weights for the weighted run: ham 0.571, spam 4.021.

| config | lr | batch | epochs | weighted loss | val macro-F1 | val, tuned t | t\* | spam P | spam R | minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| `lr3e5_bs16_e3` | 3e-5 | 16 | 3 | no | 0.9756 | **0.9849** | 0.17 | 0.989 | 0.927 | 16.6 |
| `lr5e5_bs32_e3` | 5e-5 | 32 | 3 | no | 0.9729 | 0.9762 | 0.09 | 0.968 | 0.938 | 14.3 |
| `lr2e5_bs16_e4` | 2e-5 | 16 | 4 | no | 0.9731 | 0.9762 | 0.28 | 0.958 | 0.948 | 19.6 |
| `lr3e5_bs16_e3_w` | 3e-5 | 16 | 3 | **yes** | **0.9848** | 0.9848 | 0.50 | **1.000** | 0.948 | 14.7 |

Learning rate and batch size were varied together deliberately: they interact — a larger batch gives a less noisy gradient, which tolerates a larger step — so sweeping them independently would misrepresent what was compared.

**A tie we are not going to narrate as a decision.** The top two are separated by **0.0001 macro-F1** on 773 validation rows. That is noise. The automated rule picked `lr3e5_bs16_e3`; the class-weighted run reached the same score at an uncalibrated t=0.50 with spam precision 1.000, and is arguably the better production choice for being naturally calibrated.

**Winner on test:**

| metric | value |
|---|---|
| macro-F1 @ t=0.17 | **0.9766** (95% CI 0.9595–0.9911) |
| macro-F1 at argmax | 0.9764 |
| accuracy | 0.9897 |
| spam precision / recall | 0.949 / 0.969 |
| latency | 27.7 ms/message (one forward pass, batched) |

| | pred ham | pred spam |
|---|---|---|
| **true ham** | 674 | 5 |
| **true spam** | 3 | 94 |

Eight errors in 776 messages.

### The Δ-improvement, done properly

Two independently computed macro-F1 numbers cannot tell you whether a gap is real. A **paired bootstrap** (2,000 resamples, seed 42) resamples both models over the *same* test rows, so the shared difficulty of those rows cancels.

| | macro-F1 |
|---|---|
| zero-shot baseline (`intent` @ t=0.70) | 0.6624 |
| fine-tuned DistilBERT | 0.9766 |
| **paired Δ** | **+0.3142**, 95% CI **[+0.2689, +0.3607]** |
| CI excludes zero | **yes** |
| rows they disagree on | 129 of 776 |

**The sharpest contrast in the project:** threshold calibration was worth **+0.2546** to the zero-shot model and **+0.0002** to the fine-tuned one (0.9764 → 0.9766). A model that never saw the label distribution needs its decision rule corrected by hand for a 12.4% prior. A model that trained on 3,611 labelled messages learned the prior, and the cutoff had nothing left to fix.

### int8 quantization, and why it is not uniformly safe

Not an optimisation exercise — the deployment depends on it.

**Fine-tuned model:**

| | fp32 | int8 | change |
|---|---|---|---|
| weights on disk | 267.8 MB | 138.7 MB | −129.1 MB |
| macro-F1 | 0.9766 | 0.9795 | +0.0028 |
| accuracy | 0.9897 | 0.9910 | +0.0013 |
| spam precision | 0.9495 | 0.9592 | +0.0097 |
| spam recall | 0.9691 | 0.9691 | 0.0000 |
| latency p50 (single message) | 19.0 ms | 17.9 ms | −1.1 ms |
| latency p95 | 29.5 ms | 27.3 ms | −2.2 ms |

**int8 did not improve accuracy.** The paired delta is −0.0028 with a 95% CI of [−0.0095, +0.0000], and exactly **one row of 776** changed — one ham message that went from false alarm to correct. That is a coin landing. The defensible claim is *no measurable accuracy cost*, nothing stronger.

**Zero-shot baseline, same transformation:**

| | fp32 | int8 | change |
|---|---|---|---|
| macro-F1 | 0.6624 | **0.6287** | **−0.0337** |
| spam precision | 0.377 | 0.364 | −0.013 |
| spam recall | 0.474 | **0.330** | **−0.144** |
| 95% CI | 0.6175–0.7058 | 0.5793–0.6756 | |

**Quantization cost the baseline eleven times what it cost the fine-tuned model**, and the mechanism is instructive. A fine-tuned model has a sharp decision boundary: it trained on in-distribution data and most predictions sit far from the cutoff, so rounding weights moves scores without crossing it. The zero-shot model is the opposite — its entailment scores cluster near an externally imposed threshold of 0.70, margins are thin, and small perturbations flip predictions in bulk. **How much quantization costs depends on how confident the model was to begin with**, which is not something a compression ratio tells you.

**The compression is 1.93×, not 4×**, and the arithmetic says why. `quantize_dynamic` converts Linear layers only. Of 66,955,010 parameters, roughly 43.5M are Linear and 23.4M are the embedding matrix. 43.5M at one byte plus 23.4M at four bytes ≈ 137 MB against the 138.7 MB measured. A third of the model stayed float32 because embeddings are not covered.

### Deployed performance

| | local (laptop CPU) | Render free tier (0.1 CPU, 512 MB) |
|---|---|---|
| first cold start — fetch 139 MB + load | — | **24,627 ms** |
| **model swap** (weights already on disk) | — | **7,900 ms** |
| fine-tuned inference, warm | 17.9 ms | **73–86 ms** |
| zero-shot inference, warm | 51 ms | **711 ms** |

**`load_ms` and `latency_ms` are separate fields in every response, deliberately.** 24.6 seconds of that cold start is downloading weights and has nothing to do with how fast the model is; reporting one number would make the service look 300× slower than it is. The free tier has no persistent disk, so the download repeats on every cold start — but a *swap* re-reads from the container's disk at roughly a third the cost.

---

## Cost and quality for Saguaro Telecom

**Scenario.** 120,000 subscribers, ~15 inbound SMS per subscriber per day ≈ **54 million messages per month**, 20.8 messages/second sustained. 12.4% spam by the corpus prior ≈ 6.7M spam messages monthly.

### Quality: what the Δ means in messages, not decimals

Applying the measured test-set precision and recall at that volume:

| | spam caught | spam missed | **legitimate messages wrongly blocked** |
|---|---|---|---|
| majority-class rule (deliver everything) | 0 | 6.7M | 0 |
| zero-shot baseline (served int8) | 2.2M | 4.5M | **3.9M / month** |
| zero-shot baseline (fp32) | 3.2M | 3.5M | **5.2M / month** |
| **fine-tuned DistilBERT** | **6.5M** | **0.21M** | **0.35M / month** |

The headline is not +0.3142. It is **5.2 million versus 349,000 legitimate messages silently discarded every month** — a factor of fifteen, in a failure mode the affected subscriber never sees and cannot appeal.

### Cost: three ways to answer the same question

Assumptions, stated so the arithmetic can be re-run as prices change: ~60 input tokens per call (19-token median message plus instruction) and ~5 output tokens; a representative frontier list price of **$2.50 per million input / $10.00 per million output tokens**; commodity cloud CPU at **$20 per vCPU-month**; 3× headroom over sustained throughput for peaks.

| approach | throughput basis | compute needed | **monthly cost** | macro-F1 |
|---|---|---|---|---|
| Frontier API per message | 3.24B input + 270M output tokens | n/a | **≈ $10,800** | unmeasured here |
| Self-hosted zero-shot (int8) | 51 ms/msg → 19.6 msg/s/core | ~3.2 vCPU | **≈ $64** | 0.6287 |
| **Self-hosted fine-tuned (int8)** | **17.9 ms/msg → 56 msg/s/core** | **~1.2 vCPU** | **≈ $24** | **0.9795** |

One-off costs for the fine-tuned path: 65 minutes of CPU training (under $1 of compute) and the labelling of 3,611 messages, which for this corpus was already done.

**Engineering recommendation.** Deploy the fine-tuned int8 model. Against the frontier API it is **450× cheaper per month** and the quality question is open rather than settled in the API's favour. Against self-hosted zero-shot it is **2.7× cheaper *and* 0.351 macro-F1 better** — strictly dominant, with no trade to weigh. The decisive numbers are $24 versus $10,800, and 349,000 versus 3.9 million wrongly blocked messages. Retain the zero-shot path as a cold-start capability for new label types, where its ability to work with no training data is the thing being bought.

**What would change this recommendation:** a volume below roughly 100,000 messages/month, where the frontier API's per-call cost falls under the engineering cost of maintaining a model; a label set that changes monthly; or evidence that the deployed model's accuracy on *current* traffic is materially below its accuracy on this decade-old corpus — which is unmeasured and is the first thing Saguaro should instrument.

---

## Model card

Full card on the Hub: https://huggingface.co/Imoutocon/finetunefleet-sms-spam

**Base model** `distilbert-base-uncased` · **Parameters** 66,955,010 · **max_length** 64 · **Decision threshold** 0.17, selected on validation · **Served as** int8 dynamic quantization

**Intended use.** Binary classification of short English SMS messages. A coursework demonstration, not a production filter.

**Not intended for.** Email or any text much longer than an SMS; languages other than English; modern app-based messaging or current phishing; any decision affecting a person without review.

**Known failure modes.** At the operating point above it falsely flags roughly 1 in 135 ordinary messages and misses roughly 1 in 32 spam messages. The corpus is over a decade old, so performance on contemporary spam is unmeasured and should be assumed worse.

---

## Data persisted / not persisted

| | persisted | not persisted |
|---|---|---|
| **Message content** | — | **The submitted text, in any form.** It exists only in process memory for the duration of one request. |
| **Derived from the message** | SHA-256 hash (64 hex chars), character count | Tokens, embeddings, attention weights, any reversible encoding |
| **Model output** | Predicted label, confidence, zero-shot label and confidence, agreement flag | — |
| **Operational** | Latency in ms, environment name, serving `experiments` row id, timestamp | IP address, user agent, session or account identifier, any subscriber identity |
| **Corpus** | The 5,160 public UCI messages with split labels, in `documents` | — |
| **Experiments** | Hyperparameters, metrics, CIs, confusion matrices, checkpoint paths | Model weights (those live on the Hub) |

The hash lets us notice a repeated submission without being able to reconstruct what was sent. There is no account identifier anywhere in the schema, so prediction rows cannot be linked to a person even in principle.

**Enforced, not promised.** `tests/test_privacy.py` submits a message containing distinctive strings and asserts none appear in any value of the logged row, and that the row's columns are exactly the expected set. `tests/test_supabase_roundtrip.py` repeats the check against the live database. A future change adding a convenient `"text"` field fails the build.

**Database access is two independent gates.** Postgres checks table privileges *before* consulting any row-level policy, and both must pass:

- `service_role` — full access to all three tables. Lives only in the local `.env` and Render's environment variables. Never in a browser.
- `anon` — `SELECT` on `experiments` only. Deliberately holds no grant on `documents` (the corpus is not public) or `predictions` (even hashed, the request log is not public).
- `authenticated` — nothing. The role exists but this product has no end-user accounts, so a future mistake that authenticates a user still grants no data access.

`002_grants.sql` states these explicitly rather than relying on project defaults, after a deployment where those defaults did not apply and every role — `service_role` included — was refused at the privilege check before RLS was ever reached.

---

## API

Base URL: https://fine-tune-fleet.onrender.com

| endpoint | purpose |
|---|---|
| `POST /predict` | Classify a message with the fine-tuned model |
| `POST /predict_zero_shot` | The baseline's answer for the same input |
| `GET /experiments` | The leaderboard: every run, baseline included, sorted by macro-F1 |
| `GET /healthz` | Liveness; touches neither model nor database |
| `GET /version` | What is actually being served, including which load path won |
| `GET /metrics` | In-process counters, latency percentiles, swap count |

### The one-slot registry

Both models are 139 MB int8. Together with the torch runtime they do not fit in 512 MB, so the service keeps **exactly one resident** and swaps on demand. Steady state is ~139 MB regardless of traffic pattern. Measured swap cost on Render: **7,900 ms**, reported in `load_ms` and never folded into `latency_ms`.

One refinement worth naming: when `/predict_zero_shot` is called and the fine-tuned model happens to be resident, it is scored **first**, before the swap evicts it. That is why `agree` can be recorded at all on a one-slot box — scoring it afterwards would cost a second swap.

### The comparison, live

The same message, both endpoints:

```bash
curl -X POST https://fine-tune-fleet.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "WINNER!! You have been selected to receive a 900 prize reward! Call 09061701461 now."}'
```
```json
{ "label": "spam", "spam_probability": 0.9983, "threshold": 0.17,
  "quantized": true, "latency_ms": 73.29, "load_ms": 0.0,
  "cold_start": false, "swapped": false, "environment": "render" }
```

```bash
curl -X POST https://fine-tune-fleet.onrender.com/predict_zero_shot \
  -H 'Content-Type: application/json' \
  -d '{"text": "WINNER!! You have been selected to receive a 900 prize reward! Call 09061701461 now."}'
```
```json
{ "label": "ham", "spam_probability": 0.5742, "threshold": 0.70,
  "model": "typeform/distilbert-base-uncased-mnli",
  "source": "int8-artifact:zero_shot_int8.pt",
  "latency_ms": 711.16, "load_ms": 7900.45, "swapped": true,
  "fine_tuned_label": "spam", "agree": false }
```

**The baseline calls it ham.** On a message that opens with "WINNER!!" and ends in a premium-rate number. That single disagreement is the +0.3142 made concrete — and the 711 ms against 73 ms is the inference cost of two forward passes over a longer sequence.

---

## Reproducing

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements-dev.txt

# .env needs SUPABASE_URL, SUPABASE_SERVICE_KEY, HF_TOKEN, HF_REPO_ID
# Run db/migrations/*.sql in order in the Supabase SQL editor

python -m db.load                # corpus -> Supabase, with the leakage assertion
python -m src.baseline           # zero-shot: phrasing x threshold on validation
python -m src.finetune           # 4-config sweep, ~65 min on CPU
python -m src.quantize           # int8 comparison for the fine-tuned model
python -m src.publish_model      # weights + model card -> Hugging Face Hub
python -m src.publish_int8       # pre-quantized fine-tuned artifact -> Hub
python -m src.quantize_baseline  # int8 baseline, re-scored, -> Hub

pytest -q                        # 42 tests; database tests skip without creds
```

Trainer logs for every run are in `runs/*_log.json`. Per-row predictions for both models are in `artifacts/*.json` and are what the regression tests assert against.

### Tests

**42 passing, 2 skipped by default.** CI runs on every push via GitHub Actions and needs no secrets — anything touching the live database skips, which is itself a check that the suite does not depend on credentials.

| file | what it protects |
|---|---|
| `test_metrics.py` | The hand-written metric implementations against cases computed by hand: macro-F1 punishes the degenerate always-ham model, precision and recall are not swapped, the bootstrap is deterministic under a seed |
| `test_privacy.py` | No submitted text reaches the database; the logged columns are exactly the expected set |
| `test_api.py` | Schemas, validation, the 503 explaining itself, cold start reported once, **the registry invariant that both models are never resident**, and **a simulated Supabase outage that must not fail a prediction** |
| `test_supabase_roundtrip.py` | A real write and read-back against live Postgres, the join to the serving `experiments` row, the NOT NULL attribution constraint, split counts, and both arms of the comparison present in the leaderboard |
| `test_results.py` | Regression guards: fine-tuning still beats the baseline, the paired CI still excludes zero, quantization still costs nothing measurable, the sweep still has ≥3 genuinely distinct configurations |
| `test_model.py` | Real-weights smoke test; skipped unless `RUN_MODEL_TESTS=1` |

---

## Engineering report

### Decision justification

The central design question was not which model to fine-tune but what would make the comparison *mean* anything. A fine-tuned model beating an off-the-shelf one is not a finding; it is the expected outcome, and it is trivially arranged by handicapping the baseline. Three decisions prevented that.

First, the baseline was tuned. The initial zero-shot run scored 0.4078 macro-F1, below the 0.4667 floor of a rule that never predicts spam. Shipping that as the comparison would have been dishonest, because the cause was identifiable: `argmax` over two entailment scores assumes balanced classes, and this corpus is 12.4% spam. Sweeping label phrasing and decision threshold on validation lifted the baseline to 0.6624, so the fine-tuned model had to beat a real opponent. The +0.3142 advantage survived that.

Second, every selection happened on validation and each model touched test once. The honesty check matters: the best possible threshold on test was 0.73 against the 0.70 chosen on validation, a 0.0073 difference, so the selection procedure was not fitting noise.

Third, the difference is an interval from a paired bootstrap rather than a point estimate. Resampling both models over the same rows cancels shared row difficulty; the 95% CI of [+0.2689, +0.3607] excludes zero, so the advantage is distinguishable from sampling variation in a 776-row test set.

Two decisions preceded any modelling. Deduplicating before splitting removed 414 messages; without it roughly 60 of the 776 test messages would have been text the model had memorised. And `max_length` came from the measured distribution — p95 is 54 — rather than the conventional 128, truncating 1.5% of messages and halving training time.

Deployment forced two more. In-process quantization was the original plan and does not work on 512 MB: `quantize_dynamic` holds the float32 and int8 modules simultaneously, peaking near 407 MB, and the worker was OOM-killed mid-request. Conversion moved offline. And serving both models required a one-slot registry rather than more memory, which costs a measured 7,900 ms swap — reported in `load_ms`, never folded into inference latency.

The weaknesses are known. The top two configurations differ by 0.0001 macro-F1 — noise — and the automated rule picked one; a second seed per configuration would have resolved it and was not run. The test set is 776 rows, which is why the interval is ±0.016 wide. No contrastive-embedding arm was run, which leaves the cheapest plausible alternative unmeasured. And every number comes from a corpus over a decade old, so performance on contemporary spam is genuinely unknown rather than merely unmeasured.

### Ethical reflection

A spam classifier decides, without asking, which messages a person never sees. At Saguaro's volume this one would wrongly block roughly 349,000 legitimate messages a month. That is a far better number than the baseline's 3.9 million, and it is still 349,000 conversations interrupted invisibly — the affected subscriber sees nothing and has nothing to appeal.

The concrete bias risk is distributional, not incidental. The corpus is 2000s-era UK SMS, and what the model learned as "spam-like" is that register: capitalised urgency, prize language, short numeric calls to action. Messages from small businesses confirming appointments, and messages written by non-native English speakers in a more direct or formulaic style, sit closer to that learned distribution than a casual native-speaker text does. The people most likely to be silently filtered are therefore not randomly distributed, and nothing in a 97.7% macro-F1 headline reveals it.

The mitigation is built into the service rather than recommended in a document. The decision threshold is **not baked into the weights** — it is published as `serving.json` beside the model and read at load time, so an operator who finds a group being over-filtered can raise the precision point immediately, with no retraining, no redeploy, and no code change. Alongside it, `/predict_zero_shot` and the `agree` column give a continuous second opinion: a rising disagreement rate on live traffic is an early signal that the distribution has moved away from the training corpus, and it is visible without storing a single message.

The persistence stance is stated in full in the "Data persisted / not persisted" section above, and the short version is that message text is never written anywhere — only a SHA-256 hash and a length. The temptation to log raw text "for debugging" is real and is exactly how corpora of private messages come to exist. Hashing keeps the operationally useful property, noticing repeats, and discards the content. Two tests enforce it, one against the client library and one against live Postgres.

There is a disclosure obligation too. Presenting 97.7% macro-F1 without the corpus's age and provenance would be a true statement used to create a false impression, so the model card names the limitation before the metric.

### Worldview reflection: stewardship of a fine-tuned model

*"Do not withhold good from those to whom it is due, when it is in your power to act."* — Proverbs 3:27

Fine-tuning is an act of delegation. Weights that were general become specific to one judgement, and that judgement is then exercised over other people's communication, at a scale no person reviews. Stewardship of such a thing is not mainly about building it carefully; it is about remaining answerable for it afterwards — able to say what it knows, where it fails, and who bears the cost when it does.

The most common way to withhold good in engineering is not refusing to build but building carelessly and reporting generously. This project offered that temptation repeatedly. The first baseline could have been left at 0.4078, making the fine-tuned model look heroic. The int8 comparison came back +0.0028 and could have been written up as an improvement rather than the single flipped row it was. The 24.6-second cold start could have been folded into one latency number. The 0.0001 tie could have been narrated as a decision. Each would have produced a more impressive document and a less truthful one.

The good owed to a reader of this report is an accurate picture of what was measured and how much confidence it supports. The good owed to the subscriber whose message passes through this model is a filter that does not quietly discard their mail, an operator who can move the threshold when it does, and a system that does not retain what they wrote. None of those were required by the rubric. All of them were within the power of this project to act on, which by this verse is the whole of the obligation.



---

## Contributions

**Lal Ruata** — sole contributor. Dataset pipeline and leakage controls; zero-shot baseline and its calibration analysis; four-configuration fine-tuning sweep; quantization study for both models; FastAPI service, one-slot registry, and Render deployment; Supabase schema, migrations and access controls; 42-test suite and GitHub Actions CI; model publication and card; this documentation; and the recorded presentation.



---
---

# Product 6B — FleetDeck

The customer-facing tier of FineTuneFleet: a Streamlit dashboard that turns the leaderboard above into an answer a non-technical manager can repeat in a meeting.

## Deliverables

| | |
|---|---|
| **GitHub** | https://github.com/SamRuata/fine-tune-fleet (same repository; the dashboard lives in `ui/`) |
| **Streamlit Cloud** | https://fine-tune-fleet-3kq8gsts8d7zsacpxfa5sv.streamlit.app/ |
| **Render service it targets** | https://fine-tune-fleet.onrender.com |
| **Supabase project reference** | `krtzvhgmduagjwgohlyn` |
| **Deployment reflection** | [below](#deployment-reflection) |

The deployed dashboard was verified against the **deployed** Render service and the **live** Supabase project, not a local copy of either. `API_BASE_URL` in the Streamlit Cloud secrets manager points at `https://fine-tune-fleet.onrender.com`; there is no localhost fallback anywhere in `ui/app.py`, and a missing secret produces a visible error rather than a silent default.

## The five tabs

| tab | what it does |
|---|---|
| **Concepts** | LaTeX comparison of masked LM, causal LM, span corruption, and contrastive pre-training, with a task-suitability matrix and an honest statement of when prompting a large model beats fine-tuning a small one |
| **Try It** | Sends the customer's own message to both models and renders the results side by side with each model's latency. Every call is logged server-side to `predictions` |
| **Experiment Leaderboard** | Live `SELECT` on `experiments` with the anon key, sortable, with the 95% bootstrap confidence interval beside every headline metric and overlapping intervals flagged *tied with best* |
| **Cost & Latency** | Posts a fixed 8-message batch, reads server-measured latency back from the prediction log, and compares it against an estimated frontier-LLM cost with every assumption on the same screen as the number |
| **Model Card** | Live values from `/version`, plus intended use, training data, limitations, and foreseeable misuse |

## Secrets

Three values, read only from `st.secrets`: `API_BASE_URL`, `SUPABASE_URL`, `SUPABASE_ANON_KEY` (plus `TARGET_ENVIRONMENT`). Locally they live in `.streamlit/secrets.toml`, which `.gitignore` excludes; in production they live in the Streamlit Cloud secrets manager. `secrets.toml.example` in the repository root shows the shape with no real values in it.

**No key is committed.** `.github/workflows/ci.yml` fails the build if a `.env` or `secrets.toml` ever becomes tracked.

**The `service_role` key does not exist in this tier.** It appears only in the local `.env` and in Render's environment variables. The key this dashboard carries is `anon`, which `002_grants.sql` restricts to `SELECT` on `experiments` — it holds no grant on `documents` or on `predictions` and could not read them if the code asked.

## Tier boundary, verified

**This tier loads no model weights.** `requirements.txt` at the repository root — the file Streamlit Cloud installs from — contains `streamlit`, `requests`, `supabase`, `pandas`, `pyarrow` and nothing else. There is no `torch`, no `transformers`, no `accelerate`. Every prediction crosses the network to FastAPI via `requests.post`; `ui/app.py` contains no model class, no tokenizer, and no checkpoint path.

**This tier issues no SQL writes.** Its only database call is a single `.select()` on `experiments`. There is no `.insert()`, `.update()`, `.upsert()` or `.delete()` anywhere in `ui/app.py`. Every write to Supabase — the prediction log included — happens server-side in `api/main.py` under `service_role`.

One decision deserves naming because it was the tempting shortcut. The Cost & Latency tab needs latency sourced from the prediction log, and the easy route was to grant `anon` read access to `predictions`. That would put the whole request log behind a key that ships to every browser. Instead the API aggregates server-side and exposes only summary statistics at `GET /latency_summary`. The dashboard gets its numbers; the raw log never leaves the data layer. A read-only key that can read everything is not read-only in the sense that matters.

## Failing honestly

Render's free tier sleeps, and waking it takes roughly 25–35 seconds. That is not an outage and the dashboard does not report it as one.

On any failure, `ui/app.py` probes `/healthz` — which touches neither model nor database and answers in milliseconds even mid-load — and uses the result to tell the two apart. A healthy `/healthz` alongside a failed `/predict` means the container is awake and loading weights, and the user is told to wait and shown a retry button. An unreachable `/healthz` means the service is genuinely down, and the user is told that instead, along with the URL being targeted. Either way the retry button reruns the script in place; no page reload is needed, and the dashboard recovers as soon as the service answers.

**No stale or fabricated prediction is ever rendered as live.** Results are produced only by a successful round trip and are stamped with the time they were received. When a call fails, the dashboard shows the error in the result's place rather than leaving a previous answer on screen.

## Deployment reflection

**The customer's question — cheaper, faster, good enough?** Yes on all three. At 54 million messages a month the Cost & Latency tab puts the fine-tuned model at roughly **$24** of CPU against roughly **$10,800** to send every message to a frontier API. It answers in about **80 ms** on the deployed service against **711 ms** for the untrained baseline. And the leaderboard scores it **0.980 macro-F1, 95% interval 0.963–0.992**, against **0.629** for the baseline — intervals nowhere near overlapping.

**Presentation choices.** The leaderboard shows a confidence interval beside every score and flags runs whose intervals overlap the leader as *tied with best*. The alternative — a clean ranked table, one number per run — looks far more decisive, and I nearly built it. It would have been misleading: the top two configurations differ by **0.0001** macro-F1 on 773 validation messages, which is noise. A bare ranking manufactures a winner out of a tie, and a manager repeating "config A beat config B" would be repeating something the evidence does not support.

**Worldview.** The number I wanted to leave off sits on the Model Card tab: this model wrongly flags about **1 message in 135**. Every other figure argues for deploying it; that one says what deploying it costs — at this volume, roughly 349,000 legitimate messages a month blocked, invisible to the people who sent them. *"For which of you, desiring to build a tower, does not first sit down and count the cost?"* (Luke 14:28). A recommendation that counts only the savings is not an estimate, it is a sales pitch. So it stayed.