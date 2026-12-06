"""FineTuneFleet serving tier.

Six endpoints: /predict, /predict_zero_shot, /experiments, /healthz,
/version, /metrics.

Three constraints drove every decision in this file.

MEMORY. Render's free tier is 512 MB of RAM and 0.1 CPU. The fine-tuned
DistilBERT is 268 MB in float32. Converting it to int8 inside the service
was the original design and it does not work: quantize_dynamic holds the
float32 module and the new int8 module simultaneously, peaking near 407 MB
before the torch runtime is counted, and the worker is OOM-killed mid
request. So the conversion happens once, offline, in src/quantize.py, and
the service downloads the already-quantized 139 MB artifact. The float32
path survives as a fallback for environments with memory to spare.

That is also why /predict_zero_shot is gated behind ENABLE_ZERO_SHOT. The
NLI baseline model is another 268 MB. Both resident at once does not fit,
so on Render the endpoint returns 503 with an explanation rather than
pretending the capability exists. The baseline's measured numbers remain
available through /experiments -- they were recorded when it was run on
hardware that could hold it.

PRIVACY. No submitted message text is ever written to the database. Only a
SHA-256 hash of it, plus its length. The hash lets us notice a repeated
submission without being able to reconstruct what was sent. This is
enforced by a test, not just by this comment.

HONESTY ABOUT LATENCY. Cold start and inference are reported separately.
A first request that waits 30 seconds for a model download is not a 30
second model -- conflating the two is the mistake Topic 5 made, and the
fix was to time them apart. load_ms covers acquiring the model;
latency_ms covers the forward pass only.
"""
from __future__ import annotations

import gc
import hashlib
import os
import threading
import time
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration. Every operational knob is an environment variable so that a
# failing deployment is a dashboard edit rather than a commit-and-redeploy
# cycle -- a lesson paid for during Topic 5.
# ---------------------------------------------------------------------------
MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID",
                               "Imoutocon/finetunefleet-sms-spam")
INT8_FILENAME = os.environ.get("INT8_FILENAME", "best_int8.pt")
PREFER_INT8_ARTIFACT = os.environ.get("PREFER_INT8_ARTIFACT", "1") == "1"

ZERO_SHOT_MODEL = os.environ.get("ZERO_SHOT_MODEL",
                                 "typeform/distilbert-base-uncased-mnli")
ENABLE_ZERO_SHOT = os.environ.get("ENABLE_ZERO_SHOT", "0") == "1"
QUANTIZE = os.environ.get("QUANTIZE", "1") == "1"

# Only relevant on the fallback path. DistilBERT for sequence classification
# has no tied weights, so the meta-device failure that broke BERT's MLM head
# in Topic 5 cannot occur here. Requires the accelerate package.
LOW_CPU_MEM = os.environ.get("LOW_CPU_MEM", "1") == "1"

ENVIRONMENT = os.environ.get("ENVIRONMENT", "local")
LOG_PREDICTIONS = os.environ.get("LOG_PREDICTIONS", "1") == "1"
MAX_CHARS = int(os.environ.get("MAX_CHARS", "1000"))
GIT_SHA = os.environ.get("RENDER_GIT_COMMIT", "")[:7]

# 0.1 CPU means extra threads contend rather than help.
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
torch.set_grad_enabled(False)

LABELS = ["ham", "spam"]
DEFAULT_THRESHOLD = 0.5

app = FastAPI(
    title="FineTuneFleet",
    description="Fine-tuned DistilBERT vs a zero-shot baseline for SMS spam.",
    version="1.1.0",
)


# ---------------------------------------------------------------------------
# Model holders
# ---------------------------------------------------------------------------
class FineTuned:
    """The served model. Loaded once, lazily, behind a lock.

    Lazy because Render health-checks the port before the service is useful;
    blocking startup on a large download risks the deploy being marked
    failed. Locked because two simultaneous first requests would otherwise
    both try to load, and two copies is an instant out-of-memory kill.
    """

    def __init__(self) -> None:
        self.model = None
        self.tok = None
        self.threshold = DEFAULT_THRESHOLD
        self.max_length = 64
        self.load_ms = 0.0
        self.quantized = False
        self.source = None          # which path actually produced the model
        self.fallback_reason = None
        self._lock = threading.Lock()

    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> float:
        with self._lock:
            if self.model is not None:
                return 0.0

            t0 = time.time()
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(MODEL_REPO_ID)

            model = None
            if PREFER_INT8_ARTIFACT:
                model = self._load_int8_artifact()
            if model is None:
                model = self._load_and_quantize()

            self.model = model
            self._load_serving_config()
            self.load_ms = (time.time() - t0) * 1000
            return self.load_ms

    def _load_int8_artifact(self):
        """Preferred path: download the already-quantized module.

        Nothing float32 is ever materialised, so peak memory is roughly the
        139 MB of int8 weights. This is what makes a 512 MB instance viable.
        """
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(MODEL_REPO_ID, INT8_FILENAME)
            # weights_only=False because this is a pickled nn.Module, not a
            # state dict. The file is one we produced and published; it is
            # not untrusted input.
            model = torch.load(path, map_location="cpu", weights_only=False)
            model.eval()
            self.quantized = True
            self.source = f"int8-artifact:{INT8_FILENAME}"
            gc.collect()
            return model
        except Exception as exc:
            # Version drift between the writer and this runtime lands here.
            # Degrade to slow rather than broken, and say so in /version.
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            return None

    def _load_and_quantize(self):
        """Fallback: fetch float32 and convert in process.

        Needs roughly 400 MB of headroom during the conversion. Fine on a
        laptop or a paid instance; this is the path that gets OOM-killed on
        a 512 MB box, which is why it is not the default.
        """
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
        """Fetch the operating point that was chosen on validation.

        The decision threshold is not a weight, so it does not travel inside
        the model. Shipping it alongside and reading it here is what stops
        the service from silently serving a well-trained model at the wrong
        cutoff.
        """
        try:
            import json

            from huggingface_hub import hf_hub_download

            path = hf_hub_download(MODEL_REPO_ID, "serving.json")
            cfg = json.loads(open(path, encoding="utf-8").read())
            self.threshold = float(cfg.get("threshold", DEFAULT_THRESHOLD))
            self.max_length = int(cfg.get("max_length", 64))
        except Exception:
            # A missing serving.json is survivable: argmax is a defensible
            # fallback for a model that learned the class prior from data.
            self.threshold = DEFAULT_THRESHOLD

    def predict(self, text: str) -> Dict:
        enc = self.tok(text, truncation=True, max_length=self.max_length,
                       return_tensors="pt")
        logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0]
        spam_prob = float(probs[1])
        label = int(spam_prob >= self.threshold)
        return {
            "label": LABELS[label],
            "label_id": label,
            "spam_probability": spam_prob,
            "confidence": spam_prob if label == 1 else 1.0 - spam_prob,
        }


class ZeroShot:
    """The baseline, served only where the memory budget allows it."""

    def __init__(self) -> None:
        self.pipe = None
        self.load_ms = 0.0
        self._lock = threading.Lock()
        self.template = "The purpose of this text message is {}."
        self.labels = ["to talk to someone the sender knows",
                       "to advertise a prize, product, or paid service"]
        self.threshold = float(os.environ.get("ZERO_SHOT_THRESHOLD", "0.70"))

    def ready(self) -> bool:
        return self.pipe is not None

    def load(self) -> float:
        with self._lock:
            if self.pipe is not None:
                return 0.0
            t0 = time.time()
            from transformers import pipeline

            self.pipe = pipeline("zero-shot-classification",
                                 model=ZERO_SHOT_MODEL, device=-1)
            self.load_ms = (time.time() - t0) * 1000
            return self.load_ms

    def predict(self, text: str) -> Dict:
        res = self.pipe(text, candidate_labels=self.labels,
                        hypothesis_template=self.template, truncation=True)
        scores = dict(zip(res["labels"], res["scores"]))
        spam_prob = float(scores[self.labels[1]])
        label = int(spam_prob >= self.threshold)
        return {
            "label": LABELS[label],
            "label_id": label,
            "spam_probability": spam_prob,
            "confidence": spam_prob if label == 1 else 1.0 - spam_prob,
        }


FT = FineTuned()
ZS = ZeroShot()


# ---------------------------------------------------------------------------
# Supabase. Every call is best-effort: a database outage must degrade
# logging, never the prediction the caller asked for.
# ---------------------------------------------------------------------------
_client = None


def supabase():
    global _client
    if _client is None:
        from supabase import create_client

        url, key = os.environ.get("SUPABASE_URL"), os.environ.get(
            "SUPABASE_SERVICE_KEY")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY unset")
        _client = create_client(url, key)
    return _client


METRICS = {
    "requests": 0,
    "predict": 0,
    "predict_zero_shot": 0,
    "errors": 0,
    "log_failures": 0,
    "latencies_ms": [],      # bounded below
    "started_at": time.time(),
}
_served_by: Optional[int] = None


def served_by_experiment_id() -> Optional[int]:
    """The experiments row this deployment corresponds to.

    Joining each prediction to the experiment that produced it is what makes
    the prediction log interpretable six weeks later, when there are several
    models in the table and nobody remembers which one was live.
    """
    global _served_by
    if _served_by is not None:
        return _served_by
    env = os.environ.get("SERVED_BY_EXPERIMENT_ID")
    if env:
        _served_by = int(env)
        return _served_by
    try:
        res = (supabase().table("experiments")
               .select("id,name")
               .like("name", "finetune_best%")
               .order("created_at", desc=True)
               .limit(1).execute())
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
    if len(lat) > 500:          # bounded: this process has 512 MB to live in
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
    """Liveness. Deliberately does not touch the model or the database, so
    it answers in milliseconds even during a cold load."""
    return {
        "status": "ok",
        "model_loaded": FT.ready(),
        "model_source": FT.source,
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
        "model_source": FT.source,
        "int8_artifact_preferred": PREFER_INT8_ARTIFACT,
        "fallback_reason": FT.fallback_reason,
        "quantized": FT.quantized,
        "threshold": FT.threshold if FT.ready() else None,
        "max_length": FT.max_length,
        "zero_shot_model": ZERO_SHOT_MODEL if ENABLE_ZERO_SHOT else None,
        "served_by_experiment_id": served_by_experiment_id(),
        "git_sha": GIT_SHA or None,
        "environment": ENVIRONMENT,
        "torch": torch.__version__,
    }


@app.get("/metrics")
def metrics() -> Dict:
    """In-process counters. Not Prometheus -- deliberately. The durable
    record lives in Supabase; this is the view of the current container,
    which on a free tier is short-lived."""
    import numpy as np

    lat = METRICS["latencies_ms"]
    return {
        "requests": METRICS["requests"],
        "predict": METRICS["predict"],
        "predict_zero_shot": METRICS["predict_zero_shot"],
        "errors": METRICS["errors"],
        "log_failures": METRICS["log_failures"],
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
    """The leaderboard: every run ever recorded, baseline included.

    Served from the API rather than read directly by the UI so that the
    anon key never needs to exist in more than one place.
    """
    try:
        res = (supabase().table("experiments")
               .select("id,name,base_model,lr,batch_size,epochs,macro_f1,"
                       "accuracy,spam_precision,spam_recall,ci_low,ci_high,"
                       "n_train,n_test,quantized,duration_seconds,seed,"
                       "max_length,notes,created_at")
               .order("macro_f1", desc=True)
               .limit(limit).execute())
        return {"experiments": res.data or [], "count": len(res.data or [])}
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"experiments unavailable: {exc}")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> Dict:
    METRICS["requests"] += 1
    text = check_text(req.text)

    cold = not FT.ready()
    try:
        load_ms = FT.load()
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=503,
                            detail=f"model failed to load: {exc}")

    t0 = time.time()
    try:
        out = FT.predict(text)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500,
                            detail=f"inference failed: {exc}")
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
            "environment": ENVIRONMENT}


@app.post("/predict_zero_shot")
def predict_zero_shot(req: PredictRequest) -> Dict:
    """The baseline, for side-by-side comparison -- where memory permits.

    Disabled on the 512 MB deployment. This is a deliberate, documented
    substitution rather than a hidden one: the endpoint exists, says why it
    is unavailable, and points at the recorded measurements.
    """
    METRICS["requests"] += 1
    if not ENABLE_ZERO_SHOT:
        raise HTTPException(
            status_code=503,
            detail=(
                "Zero-shot serving is disabled in this deployment. The "
                f"baseline model ({ZERO_SHOT_MODEL}) needs ~268 MB of "
                "float32 weights, which does not fit alongside the "
                "fine-tuned model in 512 MB of RAM. Its measured results "
                "are available from /experiments under base_model="
                "'zero_shot'. Set ENABLE_ZERO_SHOT=1 to serve it where "
                "memory allows."))

    text = check_text(req.text)
    cold = not ZS.ready()
    try:
        load_ms = ZS.load()
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=503,
                            detail=f"zero-shot model failed to load: {exc}")

    t0 = time.time()
    try:
        zs_out = ZS.predict(text)
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500,
                            detail=f"inference failed: {exc}")
    latency_ms = (time.time() - t0) * 1000

    METRICS["predict_zero_shot"] += 1
    record_latency(latency_ms)

    # When both models are available, log the pair and whether they agreed.
    # Disagreement rate on live traffic is the cheapest ongoing evidence
    # that fine-tuning is still earning its keep.
    ft_out = None
    if FT.ready():
        try:
            ft_out = FT.predict(text)
        except Exception:
            ft_out = None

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
            "hypothesis_template": ZS.template, "candidate_labels": ZS.labels,
            "latency_ms": round(latency_ms, 2), "load_ms": round(load_ms, 2),
            "cold_start": cold, "environment": ENVIRONMENT,
            "fine_tuned_label": ft_out["label"] if ft_out else None,
            "agree": (ft_out["label"] == zs_out["label"]) if ft_out else None}


@app.get("/", include_in_schema=False)
def root():
    """Send the bare URL somewhere useful.

    A FastAPI service has no route at / by default, so the deployment URL
    that goes in the README returns 404 to anyone who just clicks it.
    """
    from fastapi.responses import RedirectResponse

    return RedirectResponse(url="/docs")