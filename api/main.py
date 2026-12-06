"""FineTuneFleet serving tier.

Seven endpoints: /predict, /predict_zero_shot, /experiments,
/latency_summary, /healthz, /version, /metrics.

MEMORY IS THE WHOLE DESIGN. Render's free tier is 512 MB of RAM and 0.1
CPU. The fine-tuned model and the zero-shot baseline are 268 MB each in
float32 -- neither pair fits, and converting in-process does not work
either: quantize_dynamic holds the float32 and int8 modules at once,
peaking near 407 MB before the torch runtime is counted, which OOM-killed
the worker mid-request during development.

Two changes together make both endpoints serveable:

  1. Quantization happens OFFLINE (src/quantize.py, src/quantize_baseline.py)
     and the 139 MB artifacts are published to the Hub. The service never
     holds float32 weights.
  2. A one-slot registry keeps exactly ONE model resident. Calling the other
     endpoint evicts the current model and loads the other, so steady-state
     memory is ~139 MB regardless of traffic pattern.

The cost of (2) is honest and measured: alternating between endpoints forces
a swap, and the swap shows up in load_ms, separate from latency_ms. After
the first fetch the weights are on the container's disk, so a swap is a
local read rather than a download.

PRIVACY. No submitted message text is written to the database -- only a
SHA-256 hash and a character count. Enforced by tests/test_privacy.py and
again, against live Postgres, by tests/test_supabase_roundtrip.py.

HONESTY ABOUT LATENCY. load_ms covers acquiring a model; latency_ms covers
the forward pass only. A first request that waits 25 seconds for a download
is not a 25-second model.
"""
from __future__ import annotations

import gc
import hashlib
import os
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration. Every operational knob is an environment variable so a
# failing deployment is a dashboard edit rather than a commit-and-redeploy
# cycle -- a lesson paid for during Topic 5.
# ---------------------------------------------------------------------------
MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID",
                               "Imoutocon/finetunefleet-sms-spam")
INT8_FILENAME = os.environ.get("INT8_FILENAME", "best_int8.pt")
ZERO_SHOT_INT8_FILENAME = os.environ.get("ZERO_SHOT_INT8_FILENAME",
                                         "zero_shot_int8.pt")
PREFER_INT8_ARTIFACT = os.environ.get("PREFER_INT8_ARTIFACT", "1") == "1"

ZERO_SHOT_MODEL = os.environ.get("ZERO_SHOT_MODEL",
                                 "typeform/distilbert-base-uncased-mnli")
ENABLE_ZERO_SHOT = os.environ.get("ENABLE_ZERO_SHOT", "1") == "1"
QUANTIZE = os.environ.get("QUANTIZE", "1") == "1"
LOW_CPU_MEM = os.environ.get("LOW_CPU_MEM", "1") == "1"

ENVIRONMENT = os.environ.get("ENVIRONMENT", "local")
LOG_PREDICTIONS = os.environ.get("LOG_PREDICTIONS", "1") == "1"
MAX_CHARS = int(os.environ.get("MAX_CHARS", "1000"))
GIT_SHA = os.environ.get("RENDER_GIT_COMMIT", "")[:7]

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
torch.set_grad_enabled(False)

LABELS = ["ham", "spam"]
DEFAULT_THRESHOLD = 0.5

app = FastAPI(
    title="FineTuneFleet",
    description=("Fine-tuned DistilBERT vs a zero-shot NLI baseline for SMS "
                 "spam. One model resident at a time; see /metrics for swaps."),
    version="2.1.0",
)


# ---------------------------------------------------------------------------
# Model holders
# ---------------------------------------------------------------------------
class FineTuned:
    """The fine-tuned classifier. One forward pass per message."""

    kind = "finetuned"

    def __init__(self) -> None:
        self.model = None
        self.tok = None
        self.threshold = DEFAULT_THRESHOLD
        self.max_length = 64
        self.load_ms = 0.0
        self.quantized = False
        self.source = None
        self.fallback_reason = None

    def ready(self) -> bool:
        return self.model is not None

    def unload(self) -> None:
        self.model = None
        gc.collect()

    def load(self) -> float:
        if self.model is not None:
            return 0.0
        t0 = time.time()
        from transformers import AutoTokenizer

        if self.tok is None:
            self.tok = AutoTokenizer.from_pretrained(MODEL_REPO_ID)

        model = self._load_int8() if PREFER_INT8_ARTIFACT else None
        if model is None:
            model = self._load_fp32()
        self.model = model
        self._load_serving_config()
        self.load_ms = (time.time() - t0) * 1000
        return self.load_ms

    def _load_int8(self):
        """Preferred: download the already-quantized module.

        Nothing float32 is materialised, so peak memory is the 139 MB of
        int8 weights. This is what makes a 512 MB instance viable.
        """
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(MODEL_REPO_ID, INT8_FILENAME)
            # weights_only=False: this is a pickled nn.Module we published
            # ourselves, not untrusted input.
            model = torch.load(path, map_location="cpu", weights_only=False)
            model.eval()
            self.quantized = True
            self.source = f"int8-artifact:{INT8_FILENAME}"
            gc.collect()
            return model
        except Exception as exc:
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            return None

    def _load_fp32(self):
        """Fallback for environments with memory to spare."""
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_REPO_ID, low_cpu_mem_usage=LOW_CPU_MEM)
        model.eval()
        self.source = "fp32-from-hub"
        if QUANTIZE:
            model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8)
            self.quantized = True
            self.source = "fp32-from-hub+quantized-in-process"
        gc.collect()
        return model

    def _load_serving_config(self) -> None:
        """Fetch the operating point chosen on validation.

        The threshold is not a weight, so it does not travel inside the
        model. Reading it from the Hub is what stops the service from
        silently serving a well-trained model at the wrong cutoff.
        """
        try:
            import json

            from huggingface_hub import hf_hub_download

            path = hf_hub_download(MODEL_REPO_ID, "serving.json")
            cfg = json.loads(open(path, encoding="utf-8").read())
            self.threshold = float(cfg.get("threshold", DEFAULT_THRESHOLD))
            self.max_length = int(cfg.get("max_length", 64))
        except Exception:
            self.threshold = DEFAULT_THRESHOLD

    def predict(self, text: str) -> Dict:
        enc = self.tok(text, truncation=True, max_length=self.max_length,
                       return_tensors="pt")
        probs = torch.softmax(self.model(**enc).logits, dim=-1)[0]
        spam_prob = float(probs[1])
        label = int(spam_prob >= self.threshold)
        return {"label": LABELS[label], "label_id": label,
                "spam_probability": spam_prob,
                "confidence": spam_prob if label else 1.0 - spam_prob}


class ZeroShot:
    """The NLI baseline. Two forward passes per message, one per candidate.

    That doubled inference cost is a structural property of zero-shot
    classification, not an implementation detail: each candidate label
    becomes a separate hypothesis the model must score against the message.
    """

    kind = "zero_shot"

    def __init__(self) -> None:
        self.model = None
        self.tok = None
        self.load_ms = 0.0
        self.quantized = False
        self.source = None
        self.entail_index = 2
        self.template = "The purpose of this text message is {}."
        self.labels = ["to talk to someone the sender knows",
                       "to advertise a prize, product, or paid service"]
        self.threshold = float(os.environ.get("ZERO_SHOT_THRESHOLD", "0.70"))

    def ready(self) -> bool:
        return self.model is not None

    def unload(self) -> None:
        self.model = None
        gc.collect()

    def load(self) -> float:
        if self.model is not None:
            return 0.0
        t0 = time.time()
        from transformers import AutoTokenizer

        if self.tok is None:
            self.tok = AutoTokenizer.from_pretrained(ZERO_SHOT_MODEL)

        model = None
        if PREFER_INT8_ARTIFACT:
            try:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(MODEL_REPO_ID, ZERO_SHOT_INT8_FILENAME)
                model = torch.load(path, map_location="cpu",
                                   weights_only=False)
                model.eval()
                self.quantized = True
                self.source = f"int8-artifact:{ZERO_SHOT_INT8_FILENAME}"
            except Exception:
                model = None

        if model is None:
            from transformers import AutoModelForSequenceClassification

            model = AutoModelForSequenceClassification.from_pretrained(
                ZERO_SHOT_MODEL, low_cpu_mem_usage=LOW_CPU_MEM)
            model.eval()
            self.source = "fp32-from-hub"

        self.entail_index = self._entail_index(model)
        self.model = model
        gc.collect()
        self.load_ms = (time.time() - t0) * 1000
        return self.load_ms

    @staticmethod
    def _entail_index(model) -> int:
        """MNLI label order is not standardised across checkpoints, so read
        it from the config rather than hard-coding 2 and silently scoring
        contradiction."""
        id2label = getattr(model.config, "id2label", {}) or {}
        for i, name in id2label.items():
            if str(name).lower().startswith("entail"):
                return int(i)
        return len(id2label) - 1 if id2label else 2

    def predict(self, text: str) -> Dict:
        scores: List[float] = []
        for label in self.labels:
            enc = self.tok(text, self.template.format(label), truncation=True,
                           max_length=128, return_tensors="pt")
            scores.append(float(self.model(**enc).logits[0, self.entail_index]))
        arr = np.array(scores)
        e = np.exp(arr - arr.max())
        spam_prob = float((e / e.sum())[1])
        label = int(spam_prob >= self.threshold)
        return {"label": LABELS[label], "label_id": label,
                "spam_probability": spam_prob,
                "confidence": spam_prob if label else 1.0 - spam_prob}


FT = FineTuned()
ZS = ZeroShot()


class Registry:
    """Exactly one model resident at a time.

    Locked, because two concurrent first requests would otherwise both load
    and two copies is an instant OOM kill -- the failure this whole design
    exists to prevent.
    """

    def __init__(self) -> None:
        self.current: Optional[str] = None
        self.swaps = 0
        self._lock = threading.Lock()

    def acquire(self, holder) -> tuple:
        """Returns (load_ms, was_cold, swapped)."""
        with self._lock:
            if holder.ready():
                self.current = holder.kind
                return 0.0, False, False

            swapped = False
            for other in (FT, ZS):
                if other is not holder and other.ready():
                    unload = getattr(other, "unload", None)
                    if unload:
                        unload()
                        swapped = True
                        self.swaps += 1

            load_ms = holder.load()
            self.current = holder.kind
            return load_ms, True, swapped


REGISTRY = Registry()


# ---------------------------------------------------------------------------
# Supabase. Best-effort: an outage degrades logging, never the prediction.
# ---------------------------------------------------------------------------
_client = None


def supabase():
    global _client
    if _client is None:
        from supabase import create_client

        url = os.environ.get("SUPABASE_URL")
        key = os.environ.get("SUPABASE_SERVICE_KEY")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY unset")
        _client = create_client(url, key)
    return _client


METRICS = {
    "requests": 0, "predict": 0, "predict_zero_shot": 0,
    "errors": 0, "log_failures": 0,
    "latencies_ms": [], "started_at": time.time(),
}
_served_by: Optional[int] = None


def served_by_experiment_id() -> Optional[int]:
    """The experiments row this deployment corresponds to.

    Joining each prediction to the experiment that produced it is what makes
    the log interpretable later, when several models are in the table and
    nobody remembers which was live.
    """
    global _served_by
    if _served_by is not None:
        return _served_by
    env = os.environ.get("SERVED_BY_EXPERIMENT_ID")
    if env:
        _served_by = int(env)
        return _served_by
    try:
        res = (supabase().table("experiments").select("id,name")
               .like("name", "finetune_best%")
               .order("created_at", desc=True).limit(1).execute())
        if res.data:
            _served_by = int(res.data[0]["id"])
    except Exception:
        _served_by = None
    return _served_by


def log_prediction(row: Dict) -> None:
    if not LOG_PREDICTIONS:
        return
    try:
        supabase().table("predictions").insert(row).execute()
    except Exception:
        METRICS["log_failures"] += 1


def record_latency(ms: float) -> None:
    lat = METRICS["latencies_ms"]
    lat.append(ms)
    if len(lat) > 500:
        del lat[:len(lat) - 500]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    text: str = Field(..., description="An SMS message to classify")


class PredictResponse(BaseModel):
    label: str
    label_id: int
    spam_probability: float
    confidence: float
    threshold: float
    model: str
    quantized: bool
    latency_ms: float
    load_ms: float
    cold_start: bool
    swapped: bool
    environment: str


def check_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty")
    if len(text) > MAX_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"text is {len(text)} characters; limit is {MAX_CHARS}")
    return text


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/healthz")
def healthz() -> Dict:
    """Liveness. Touches neither model nor database, so it answers in
    milliseconds even during a cold load."""
    return {
        "status": "ok",
        "resident_model": REGISTRY.current,
        "model_swaps": REGISTRY.swaps,
        "fine_tuned_loaded": FT.ready(),
        "zero_shot_enabled": ENABLE_ZERO_SHOT,
        "zero_shot_loaded": ZS.ready(),
        "environment": ENVIRONMENT,
        "uptime_seconds": round(time.time() - METRICS["started_at"], 1),
    }


@app.get("/version")
def version() -> Dict:
    return {
        "service": "FineTuneFleet",
        "version": app.version,
        "model_repo": MODEL_REPO_ID,
        "fine_tuned_source": FT.source,
        "zero_shot_source": ZS.source,
        "int8_artifact_preferred": PREFER_INT8_ARTIFACT,
        "fallback_reason": FT.fallback_reason,
        "quantized": FT.quantized,
        "threshold": FT.threshold if FT.ready() else None,
        "zero_shot_threshold": ZS.threshold,
        "max_length": FT.max_length,
        "zero_shot_model": ZERO_SHOT_MODEL if ENABLE_ZERO_SHOT else None,
        "one_slot_registry": True,
        "resident_model": REGISTRY.current,
        "served_by_experiment_id": served_by_experiment_id(),
        "git_sha": GIT_SHA or None,
        "environment": ENVIRONMENT,
        "torch": torch.__version__,
    }


@app.get("/metrics")
def metrics() -> Dict:
    """In-process counters. Not Prometheus, deliberately: the durable record
    lives in Supabase, and a free-tier container is short-lived."""
    lat = METRICS["latencies_ms"]
    return {
        "requests": METRICS["requests"],
        "predict": METRICS["predict"],
        "predict_zero_shot": METRICS["predict_zero_shot"],
        "errors": METRICS["errors"],
        "log_failures": METRICS["log_failures"],
        "model_swaps": REGISTRY.swaps,
        "resident_model": REGISTRY.current,
        "latency_ms": {
            "n": len(lat),
            "p50": float(np.percentile(lat, 50)) if lat else None,
            "p95": float(np.percentile(lat, 95)) if lat else None,
            "mean": float(np.mean(lat)) if lat else None,
        },
        "model_load_ms": FT.load_ms,
        "uptime_seconds": round(time.time() - METRICS["started_at"], 1),
        "environment": ENVIRONMENT,
    }


@app.get("/experiments")
def experiments(limit: int = 50) -> Dict:
    """The leaderboard: every run ever recorded, baseline included."""
    try:
        res = (supabase().table("experiments")
               .select("id,name,base_model,lr,batch_size,epochs,macro_f1,"
                       "accuracy,spam_precision,spam_recall,ci_low,ci_high,"
                       "n_train,n_test,quantized,duration_seconds,seed,"
                       "max_length,notes,created_at")
               .order("macro_f1", desc=True).limit(limit).execute())
        return {"experiments": res.data or [], "count": len(res.data or [])}
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"experiments unavailable: {exc}")


@app.get("/latency_summary")
def latency_summary(environment: str = "render", limit: int = 1000) -> Dict:
    """Aggregated latency and agreement, computed from the predictions log.

    This endpoint exists because of a deliberate boundary decision. The
    interface tier needs latency figures sourced from real traffic, but
    `anon` -- the key a browser-facing app carries -- has no grant on
    `predictions`, and granting one would expose the whole request log to
    anybody who opened dev tools.

    So the aggregation happens here, server-side, under service_role, and
    only summary statistics cross the network. The UI gets the numbers it
    needs; the raw log never leaves the data layer. A read-only key that
    can read everything is not read-only in the sense that matters.

    Returns no per-row data by design, and nothing that could identify a
    single request.
    """
    try:
        res = (supabase().table("predictions")
               .select("latency_ms,n_chars,created_at,fine_tuned_output,"
                       "zero_shot_output,agree,served_by_experiment_id")
               .eq("environment", environment)
               .order("created_at", desc=True)
               .limit(limit).execute())
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"prediction log unavailable: {exc}")

    rows = res.data or []
    if not rows:
        return {"environment": environment, "n": 0,
                "note": ("no predictions logged for this environment yet -- "
                         "run a batch from the Try It tab first")}

    def stats(values: List[float]) -> Dict:
        if not values:
            return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
        arr = np.array(values, dtype=float)
        return {"n": int(arr.size),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "mean_ms": round(float(arr.mean()), 2)}

    # A row with zero_shot_output set was served by the baseline; the rest
    # were served by the fine-tuned model. Separating them matters: the two
    # differ by roughly an order of magnitude and averaging them together
    # would describe neither.
    ft = [float(r["latency_ms"]) for r in rows
          if r.get("zero_shot_output") is None
          and r.get("latency_ms") is not None]
    zs = [float(r["latency_ms"]) for r in rows
          if r.get("zero_shot_output") is not None
          and r.get("latency_ms") is not None]

    paired = [r for r in rows if r.get("agree") is not None]
    agreed = sum(1 for r in paired if r["agree"])

    chars = [int(r["n_chars"]) for r in rows if r.get("n_chars") is not None]
    mean_chars = float(np.mean(chars)) if chars else 0.0

    stamps = sorted(r["created_at"] for r in rows if r.get("created_at"))

    return {
        "environment": environment,
        "n": len(rows),
        "window": {"from": stamps[0] if stamps else None,
                   "to": stamps[-1] if stamps else None},
        "fine_tuned": stats(ft),
        "zero_shot": stats(zs),
        "agreement": {
            "n": len(paired),
            "agree": agreed,
            "disagree": len(paired) - agreed,
            # Disagreement rate on live traffic is the cheapest ongoing
            # evidence that fine-tuning is still earning its keep.
            "rate": round(agreed / len(paired), 4) if paired else None,
        },
        "message_size": {
            "mean_chars": round(mean_chars, 1),
            # ~4 characters per token is the usual rule of thumb for English.
            # Stated here so the UI can show the assumption next to the cost
            # figure it feeds, rather than burying it.
            "estimated_tokens_per_message": round(mean_chars / 4.0, 1),
            "chars_per_token_assumed": 4.0,
        },
        "served_by_experiment_ids": sorted(
            {int(r["served_by_experiment_id"]) for r in rows
             if r.get("served_by_experiment_id") is not None}),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> Dict:
    METRICS["requests"] += 1
    text = check_text(req.text)

    try:
        load_ms, cold, swapped = REGISTRY.acquire(FT)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=503,
                            detail=f"model failed to load: {exc}")

    t0 = time.time()
    try:
        out = FT.predict(text)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500, detail=f"inference failed: {exc}")
    latency_ms = (time.time() - t0) * 1000

    METRICS["predict"] += 1
    record_latency(latency_ms)

    # The hash goes to the database; the text does not, and does not leave
    # this function.
    log_prediction({
        "request_hash": sha256(text),
        "fine_tuned_output": out["label"],
        "fine_tuned_confidence": out["confidence"],
        "zero_shot_output": None,
        "zero_shot_confidence": None,
        "agree": None,
        "latency_ms": round(latency_ms, 2),
        "served_by_experiment_id": served_by_experiment_id(),
        "n_chars": len(text),
        "environment": ENVIRONMENT,
    })

    return {**out, "threshold": FT.threshold, "model": MODEL_REPO_ID,
            "quantized": FT.quantized, "latency_ms": round(latency_ms, 2),
            "load_ms": round(load_ms, 2), "cold_start": cold,
            "swapped": swapped, "environment": ENVIRONMENT}


@app.post("/predict_zero_shot")
def predict_zero_shot(req: PredictRequest) -> Dict:
    """The baseline's answer for the same input /predict classifies.

    If the fine-tuned model happens to be resident, it is scored FIRST and
    its answer included, so the pair and their agreement are recorded for
    free -- before the swap evicts it. One swap per call, never two.
    """
    METRICS["requests"] += 1
    if not ENABLE_ZERO_SHOT:
        raise HTTPException(
            status_code=503,
            detail=("Zero-shot serving is disabled in this deployment. Set "
                    "ENABLE_ZERO_SHOT=1 to serve it. Measured results are "
                    "available from /experiments under base_model="
                    "'zero_shot'."))

    text = check_text(req.text)

    # Free comparison: only while the fine-tuned model is still in memory.
    ft_out = None
    if FT.ready():
        try:
            ft_out = FT.predict(text)
        except Exception:
            ft_out = None

    try:
        load_ms, cold, swapped = REGISTRY.acquire(ZS)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=503,
                            detail=f"zero-shot model failed to load: {exc}")

    t0 = time.time()
    try:
        zs_out = ZS.predict(text)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500, detail=f"inference failed: {exc}")
    latency_ms = (time.time() - t0) * 1000

    METRICS["predict_zero_shot"] += 1
    record_latency(latency_ms)

    log_prediction({
        "request_hash": sha256(text),
        "fine_tuned_output": ft_out["label"] if ft_out else None,
        "fine_tuned_confidence": ft_out["confidence"] if ft_out else None,
        "zero_shot_output": zs_out["label"],
        "zero_shot_confidence": zs_out["confidence"],
        "agree": (ft_out["label"] == zs_out["label"]) if ft_out else None,
        "latency_ms": round(latency_ms, 2),
        "served_by_experiment_id": served_by_experiment_id(),
        "n_chars": len(text),
        "environment": ENVIRONMENT,
    })

    return {**zs_out, "threshold": ZS.threshold, "model": ZERO_SHOT_MODEL,
            "quantized": ZS.quantized, "source": ZS.source,
            "hypothesis_template": ZS.template, "candidate_labels": ZS.labels,
            "latency_ms": round(latency_ms, 2), "load_ms": round(load_ms, 2),
            "cold_start": cold, "swapped": swapped,
            "environment": ENVIRONMENT,
            "fine_tuned_label": ft_out["label"] if ft_out else None,
            "agree": (ft_out["label"] == zs_out["label"]) if ft_out else None}


@app.get("/", include_in_schema=False)
def root():
    """Send the bare URL somewhere useful. FastAPI has no route at / by
    default, so the deployment URL in the README would 404."""
    from fastapi.responses import RedirectResponse

    return RedirectResponse(url="/docs")