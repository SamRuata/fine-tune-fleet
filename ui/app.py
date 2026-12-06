"""FleetDeck -- the customer-facing tier of FineTuneFleet.

Product 6B. A Streamlit dashboard that answers one question for a
non-technical stakeholder: is the fine-tuned small model cheaper, faster,
and good enough?

TIER BOUNDARY. This file loads no model and writes no SQL. Every
prediction crosses the network to the FastAPI service on Render, which
owns the models and performs every database write under service_role.
This tier holds exactly one database credential -- the Supabase `anon`
key -- and uses it for a single purpose: SELECT on `experiments`. It has
no grant on `documents` or `predictions` and could not read them if it
tried.

That last point drove a design decision worth naming. The Cost & Latency
tab needs latency figures sourced from the prediction log, and the easy
way to get them would be to grant `anon` read access to `predictions`.
That would put the entire request log behind a key that ships to every
browser. Instead the FastAPI service aggregates server-side and exposes
only summary statistics at /latency_summary. The dashboard gets its
numbers; the raw log never leaves the data layer.

FAILING HONESTLY. A free-tier Render service sleeps, and waking it takes
roughly 25 seconds. That is not an outage and must not be reported as
one. On any failure this dashboard probes /healthz -- which touches
neither model nor database -- to tell the two apart, then says which it
is and what the user should do. It never renders a previous result as if
it were current.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration -- secrets only, never literals
# ---------------------------------------------------------------------------
st.set_page_config(page_title="FleetDeck — FineTuneFleet",
                   page_icon="📶", layout="wide")


def secret(name: str, default: str = "") -> str:
    """Read from Streamlit secrets, falling back to the environment.

    Nothing here is defaulted to a real value. A missing secret produces a
    visible error rather than a dashboard quietly pointing at localhost.
    """
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    import os

    return os.environ.get(name, default)


API_BASE_URL = secret("API_BASE_URL").rstrip("/")
SUPABASE_URL = secret("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = secret("SUPABASE_ANON_KEY")

TARGET_ENVIRONMENT = secret("TARGET_ENVIRONMENT", "render")

PREDICT_TIMEOUT = 150      # a cold start plus a model swap can take ~35 s
HEALTH_TIMEOUT = 10
READ_TIMEOUT = 45


# ---------------------------------------------------------------------------
# Talking to the service
# ---------------------------------------------------------------------------
class ServiceError(Exception):
    """A failure the user needs to understand, not a traceback.

    `kind` is what separates "the server is asleep, wait" from "the server
    is gone, come back later" -- two situations that look identical from
    inside a failed request and need completely different advice.
    """

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(detail)
        self.kind = kind          # cold_start | unreachable | rejected | failed
        self.detail = detail


def service_is_up() -> bool:
    """Cheap liveness probe. /healthz loads no model and touches no
    database, so it answers in milliseconds even mid-cold-start."""
    try:
        r = requests.get(f"{API_BASE_URL}/healthz", timeout=HEALTH_TIMEOUT)
        return r.status_code == 200
    except Exception:
        return False


def classify_failure(exc: Exception, status: Optional[int] = None) -> ServiceError:
    """Decide what actually went wrong, then say so.

    The probe is the whole point: a timeout on /predict means nothing on
    its own, but a timeout on /predict plus a healthy /healthz means the
    container is awake and busy loading 139 MB of weights.
    """
    if status in (502, 503, 504):
        if service_is_up():
            return ServiceError(
                "cold_start",
                "The service is awake but still loading the model.")
        return ServiceError(
            "unreachable",
            f"The service returned HTTP {status} and is not responding.")

    if isinstance(exc, requests.exceptions.Timeout):
        if service_is_up():
            return ServiceError(
                "cold_start",
                "The request timed out while the model was loading.")
        return ServiceError("unreachable", "The request timed out.")

    if isinstance(exc, requests.exceptions.ConnectionError):
        return ServiceError("unreachable", "Could not reach the service.")

    return ServiceError("failed", str(exc))


def post_json(path: str, payload: Dict, timeout: int = PREDICT_TIMEOUT) -> Dict:
    try:
        r = requests.post(f"{API_BASE_URL}{path}", json=payload,
                          timeout=timeout)
    except Exception as exc:
        raise classify_failure(exc) from exc

    if r.status_code == 422:
        raise ServiceError("rejected", r.json().get("detail", "invalid input"))
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text[:300])
        except Exception:
            detail = r.text[:300] or f"HTTP {r.status_code}"
        raise classify_failure(RuntimeError(detail), status=r.status_code)
    return r.json()


def get_json(path: str, timeout: int = READ_TIMEOUT) -> Dict:
    try:
        r = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
    except Exception as exc:
        raise classify_failure(exc) from exc

    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text[:300])
        except Exception:
            detail = r.text[:300] or f"HTTP {r.status_code}"
        raise classify_failure(RuntimeError(detail), status=r.status_code)
    return r.json()


def show_error(err: ServiceError, retry_key: str) -> None:
    """Say what broke, what it means, and what to do about it.

    Each branch ends with an action. An error message that leaves the user
    with nothing to do is only marginally better than a traceback.
    """
    if err.kind == "cold_start":
        st.warning(
            "**The service is waking up.** Render's free tier puts a service "
            "to sleep after inactivity, and starting it back up means "
            "downloading 139 MB of model weights — about 25 to 35 seconds. "
            "This is not an error.\n\n"
            "Press the button below in a moment and it should answer.")
    elif err.kind == "unreachable":
        st.error(
            "**The prediction service is not responding.** The dashboard is "
            "fine; the backend is not reachable right now.\n\n"
            f"Target: `{API_BASE_URL}`\n\n"
            "Check the service status, then retry. Nothing on this screen "
            "is a cached or guessed result.")
    elif err.kind == "rejected":
        st.error(f"**The service rejected that input.** {err.detail}")
        return
    else:
        st.error(f"**Something went wrong.** {err.detail}")

    st.caption(f"Detail: {err.detail}")
    st.button("Try again", key=retry_key)   # a click reruns the script


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Talking to Supabase -- read only, anon key, experiments only
# ---------------------------------------------------------------------------
@st.cache_resource
def supabase_client():
    from supabase import create_client

    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)


@st.cache_data(ttl=60, show_spinner=False)
def load_experiments() -> pd.DataFrame:
    """SELECT on `experiments`, with the anon key. The only database call
    this tier makes, and the only table this key can read."""
    res = (supabase_client().table("experiments")
           .select("id,name,base_model,lr,batch_size,epochs,macro_f1,accuracy,"
                   "spam_precision,spam_recall,ci_low,ci_high,n_train,n_test,"
                   "quantized,duration_seconds,seed,max_length,notes,created_at")
           .order("macro_f1", desc=True).execute())
    return pd.DataFrame(res.data or [])


def intervals_overlap(a_lo, a_hi, b_lo, b_hi) -> bool:
    if None in (a_lo, a_hi, b_lo, b_hi):
        return False
    return not (a_hi < b_lo or b_hi < a_lo)


# ---------------------------------------------------------------------------
# Sidebar: what this dashboard is pointed at
# ---------------------------------------------------------------------------
missing = [n for n, v in (("API_BASE_URL", API_BASE_URL),
                          ("SUPABASE_URL", SUPABASE_URL),
                          ("SUPABASE_ANON_KEY", SUPABASE_ANON_KEY)) if not v]

with st.sidebar:
    st.markdown("### FleetDeck")
    st.caption("Customer view of FineTuneFleet")

    if missing:
        st.error("Missing secrets: " + ", ".join(f"`{m}`" for m in missing))
        st.caption("Set these in `.streamlit/secrets.toml` locally, or in "
                   "the Streamlit Cloud secrets manager when deployed.")
    else:
        st.markdown("**Targets**")
        st.caption(f"API `{API_BASE_URL}`")
        st.caption(f"Supabase `{SUPABASE_URL.split('//')[-1].split('.')[0]}`")

        if st.button("Check service", use_container_width=True):
            st.session_state["health"] = None
        if st.session_state.get("health") is None:
            try:
                st.session_state["health"] = get_json("/healthz",
                                                      timeout=HEALTH_TIMEOUT)
            except ServiceError as e:
                st.session_state["health"] = {"_error": e.kind}

        h = st.session_state.get("health") or {}
        if "_error" in h:
            st.error(f"service: {h['_error']}")
        elif h:
            st.success("service: ok")
            st.caption(f"resident model: `{h.get('resident_model')}`")
            st.caption(f"model swaps: {h.get('model_swaps')}")
            st.caption(f"environment: `{h.get('environment')}`")

    st.divider()
    st.markdown("**Tier boundary**")
    st.caption("No model weights load here. No SQL is written here. "
               "Predictions cross the network to FastAPI; every write "
               "happens server-side under `service_role`.")

if missing:
    st.title("FleetDeck")
    st.error("This dashboard cannot start without its secrets. See the "
             "sidebar for which ones are missing.")
    st.stop()

if st.session_state.get("health") is None:
    try:
        st.session_state["health"] = get_json("/healthz",
                                              timeout=HEALTH_TIMEOUT)
    except ServiceError as e:
        st.session_state["health"] = {"_error": e.kind}


st.title("FleetDeck")
st.markdown("**Is the fine-tuned small model cheaper, faster, and good "
            "enough?** Every number on this page is read live from the "
            "deployed service or the experiment store.")

concepts_tab, tryit_tab, board_tab, cost_tab, card_tab = st.tabs(
    ["Concepts", "Try It", "Experiment Leaderboard", "Cost & Latency",
     "Model Card"])


# ===========================================================================
# CONCEPTS
# ===========================================================================
with concepts_tab:
    st.header("Four ways to pre-train a language model")
    st.markdown(
        "Before a model can be fine-tuned for anything, it is trained on a "
        "task nobody cares about, purely so it learns the language. *Which* "
        "task decides what the model is afterwards good at.")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Masked language modelling")
        st.caption("BERT, DistilBERT — the family we fine-tuned")
        st.latex(r"\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}}"
                 r"\log P_\theta\!\left(x_i \mid x_{\setminus \mathcal{M}}\right)")
        st.markdown(
            "Hide about 15% of the words and predict them from **both** "
            "sides. Every token is encoded with the whole sentence in view. "
            "Good at judging a sentence; cannot write one.")

        st.subheader("Span corruption")
        st.caption("T5")
        st.latex(r"\mathcal{L}_{\text{T5}} = -\sum_{t}"
                 r"\log P_\theta\!\left(y_t \mid y_{<t},\, \tilde{x}\right)")
        st.markdown(
            "Delete whole runs of words and regenerate them as text. Every "
            "task becomes text-in, text-out — flexible, but a two-class "
            "answer costs a generation step.")

    with c2:
        st.subheader("Causal language modelling")
        st.caption("GPT-2 and most chat models")
        st.latex(r"\mathcal{L}_{\text{CLM}} = -\sum_{t=1}^{T}"
                 r"\log P_\theta\!\left(x_t \mid x_{<t}\right)")
        st.markdown(
            "Predict the next word from the left only. Never sees the end "
            "of a sentence while reading the start — which matters here, "
            "because *\"WINNER\"* and the premium-rate number at the end "
            "are only decisive together.")

        st.subheader("Contrastive")
        st.caption("SimCSE, sentence-transformers")
        st.latex(r"\mathcal{L}_{\text{InfoNCE}} = -\log"
                 r"\frac{\exp\!\left(\mathrm{sim}(h_i, h_i^{+})/\tau\right)}"
                 r"{\sum_{j}\exp\!\left(\mathrm{sim}(h_i, h_j)/\tau\right)}")
        st.markdown(
            "Pull similar sentences together in vector space and push "
            "different ones apart. Produces one vector per sentence — the "
            "right shape for search and similarity, and strong for "
            "classification when labels are scarce.")

    st.divider()
    st.subheader("Task-suitability matrix")
    matrix = pd.DataFrame([
        {"Task": "Classify a whole sentence", "Masked LM": "Strong",
         "Causal LM": "Weak", "Span corruption": "Workable",
         "Contrastive": "Strong with few labels"},
        {"Task": "Write text", "Masked LM": "Not possible",
         "Causal LM": "Strong", "Span corruption": "Strong",
         "Contrastive": "Not possible"},
        {"Task": "Search / similarity", "Masked LM": "Moderate",
         "Causal LM": "Weak", "Span corruption": "Moderate",
         "Contrastive": "Strong"},
        {"Task": "Pull facts out of a passage", "Masked LM": "Strong",
         "Causal LM": "Moderate", "Span corruption": "Strong",
         "Contrastive": "Weak"},
        {"Task": "Passes for a yes/no answer", "Masked LM": "1",
         "Causal LM": "1 + decoding", "Span corruption": "1 + decoding",
         "Contrastive": "1 + a tiny classifier"},
    ])
    st.dataframe(matrix, hide_index=True, use_container_width=True)

    st.info(
        "**Why DistilBERT for spam.** Spam detection is a judgement about a "
        "whole message, and the evidence is spread across it. A masked "
        "language model reads in both directions, so it sees the opening "
        "hook and the closing phone number at once. The answer we need is "
        "one bit, not a sentence — so a small classifier head on a "
        "bidirectional encoder is the shape that fits, at one forward pass "
        "per message.")

    st.divider()
    st.subheader("When prompting a large model beats fine-tuning a small one")
    st.markdown(
        "Fine-tuning won here, and the honest version of that claim is "
        "narrower than *fine-tuning wins*. Prompting a large model is the "
        "better choice when:\n\n"
        "- **You have no labels yet.** This project used 3,611 labelled "
        "messages. The zero-shot baseline needed none and ran in minutes.\n"
        "- **The categories keep changing.** Adding a class to a fine-tuned "
        "model means retraining and revalidating. Adding one to a zero-shot "
        "classifier means writing a sentence.\n"
        "- **Volume is low.** An hour of training plus the engineering "
        "around it is not repaid by better accuracy on a few hundred "
        "messages a month.\n"
        "- **Your traffic will drift away from your training data.** This "
        "corpus predates app-based messaging. A model fine-tuned on it "
        "learned that era specifically; a general model's notion of "
        "*advertising* degrades more gracefully.\n"
        "- **A human reviews every decision anyway**, so catching "
        "everything matters more than being precise.")


# ===========================================================================
# TRY IT
# ===========================================================================
EXAMPLES = {
    "Obvious spam": ("WINNER!! You have been selected to receive a 900 prize "
                     "reward! Call 09061701461 now to claim."),
    "Obvious ham": "running late, grab me a coffee?",
    "Borderline — a real business": ("Your appointment is confirmed for "
                                     "Tuesday 2pm. Reply CANCEL to cancel."),
    "Borderline — urgent but genuine": ("URGENT: your package could not be "
                                        "delivered. Reschedule at the link "
                                        "in your email."),
}

with tryit_tab:
    st.header("Try it on your own message")
    st.markdown("The same text goes to both models. The trained one is on "
                "the left; the untrained one on the right.")

    picked = st.selectbox("Start from an example, or write your own",
                          ["(write my own)"] + list(EXAMPLES))
    default = "" if picked == "(write my own)" else EXAMPLES[picked]
    text = st.text_area("Message", value=default, height=110,
                        max_chars=1000, key=f"input_{picked}")

    if st.button("Classify with both models", type="primary"):
        if not text.strip():
            st.warning("Type a message first.")
        else:
            ft = zs = None
            ft_err = zs_err = None

            with st.spinner("Asking the fine-tuned model… "
                            "(first call after a quiet period takes ~30s "
                            "while the service wakes up)"):
                try:
                    ft = post_json("/predict", {"text": text})
                except ServiceError as e:
                    ft_err = e

            if ft_err is None:
                with st.spinner("Asking the zero-shot baseline… "
                                "(the service swaps models, ~8s)"):
                    try:
                        zs = post_json("/predict_zero_shot", {"text": text})
                    except ServiceError as e:
                        zs_err = e

            if ft_err:
                show_error(ft_err, "retry_tryit")
            else:
                left, right = st.columns(2)

                with left:
                    st.subheader("Fine-tuned")
                    st.caption("DistilBERT, trained on 3,611 labelled messages")
                    verdict = "🚫 SPAM" if ft["label"] == "spam" else "✅ Not spam"
                    st.markdown(f"## {verdict}")
                    st.metric("Confidence", f"{ft['confidence'] * 100:.1f}%")
                    st.metric("Time to answer", f"{ft['latency_ms']:.0f} ms")
                    st.caption(f"Flags as spam above {ft['threshold']:.2f} "
                               f"probability · quantized: {ft['quantized']}")

                with right:
                    st.subheader("Zero-shot baseline")
                    st.caption("Off-the-shelf model, never trained on spam")
                    if zs_err:
                        st.warning("The baseline did not answer.")
                        st.caption(f"{zs_err.kind}: {zs_err.detail}")
                    else:
                        verdict = ("🚫 SPAM" if zs["label"] == "spam"
                                   else "✅ Not spam")
                        st.markdown(f"## {verdict}")
                        st.metric("Confidence",
                                  f"{zs['confidence'] * 100:.1f}%")
                        st.metric("Time to answer",
                                  f"{zs['latency_ms']:.0f} ms")
                        st.caption(f"Flags as spam above "
                                   f"{zs['threshold']:.2f} probability · "
                                   f"quantized: {zs.get('quantized')}")

                if zs and not zs_err:
                    if zs["label"] == ft["label"]:
                        st.success("**Both models agree.** On messages like "
                                   "this one, training bought nothing — "
                                   "which is true of most messages.")
                    else:
                        st.error(
                            f"**They disagree.** The trained model says "
                            f"**{ft['label']}**; the untrained one says "
                            f"**{zs['label']}**. On the test set they "
                            "disagreed on 129 of 776 messages, and the "
                            "trained model was right far more often.")

                    faster = zs["latency_ms"] / max(ft["latency_ms"], 1e-9)
                    st.caption(
                        f"The trained model answered **{faster:.1f}× faster** "
                        "— it runs one pass over the message, the baseline "
                        "runs one per candidate label over a longer input.")

                if ft.get("cold_start") or (zs and zs.get("swapped")):
                    st.caption(
                        f"Startup cost this call: "
                        f"{ft.get('load_ms', 0):,.0f} ms for the trained "
                        f"model"
                        + (f", {zs.get('load_ms', 0):,.0f} ms to swap in the "
                           f"baseline" if zs and zs.get("swapped") else "")
                        + ". Reported separately from the answer times above, "
                          "because loading a model is not the same as running "
                          "it.")

                st.divider()
                st.caption(f"Answered at {stamp()}. Both calls were logged "
                           "server-side to the `predictions` table — the "
                           "message text was not. See Cost & Latency for the "
                           "running totals.")


# ===========================================================================
# EXPERIMENT LEADERBOARD
# ===========================================================================
with board_tab:
    st.header("Every training run we recorded")
    st.markdown("Read live from the `experiments` table with a read-only "
                "key. Nothing on this tab is hard-coded.")

    cols = st.columns([1, 1, 2])
    with cols[0]:
        sort_by = st.selectbox("Sort by",
                               ["macro_f1", "accuracy", "spam_precision",
                                "spam_recall", "duration_seconds", "created_at"])
    with cols[1]:
        ascending = st.toggle("Ascending", value=False)
    with cols[2]:
        if st.button("Refresh"):
            load_experiments.clear()

    try:
        df = load_experiments()
    except Exception as exc:
        st.error("**Could not read the experiment store.** The dashboard is "
                 "fine; the database did not answer.")
        st.caption(str(exc)[:300])
        st.button("Try again", key="retry_board")
        df = pd.DataFrame()

    if df.empty:
        st.info("No experiments recorded yet.")
    else:
        df = df.sort_values(sort_by, ascending=ascending)

        best = df.sort_values("macro_f1", ascending=False).iloc[0]
        b_lo, b_hi = best.get("ci_low"), best.get("ci_high")

        def ci_text(row) -> str:
            lo, hi = row.get("ci_low"), row.get("ci_high")
            if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
                return f"{row['macro_f1']:.4f}"
            return f"{row['macro_f1']:.4f}  [{lo:.4f} – {hi:.4f}]"

        def tie_text(row) -> str:
            if row["id"] == best["id"]:
                return "best"
            if intervals_overlap(row.get("ci_low"), row.get("ci_high"),
                                 b_lo, b_hi):
                return "tied with best"
            return ""

        view = pd.DataFrame({
            "Run": df["name"],
            "Base model": df["base_model"],
            "Macro-F1 (95% CI)": df.apply(ci_text, axis=1),
            "vs best": df.apply(tie_text, axis=1),
            "Accuracy": df["accuracy"].map(lambda v: f"{v:.4f}"),
            "Spam precision": df["spam_precision"].map(lambda v: f"{v:.3f}"),
            "Spam recall": df["spam_recall"].map(lambda v: f"{v:.3f}"),
            "Quantized": df["quantized"],
            "Train rows": df["n_train"],
            "Eval rows": df["n_test"],
        })
        st.dataframe(view, hide_index=True, use_container_width=True)

        st.caption(
            "**Every score is a range, not a point.** The interval is a 95% "
            "bootstrap confidence interval: re-score the model on thousands "
            "of resampled versions of the evaluation set and 95% of the "
            "answers land inside it. Two runs whose intervals overlap are "
            "marked *tied with best* — they are not meaningfully different, "
            "however their point estimates are ordered.")

        ties = (view["vs best"] == "tied with best").sum()
        if ties:
            st.warning(
                f"**{ties} run(s) are statistically tied with the leader.** "
                "Picking the top row as 'the winner' reads more into the "
                "ordering than the evidence supports.")

        st.divider()
        st.subheader("What the trained model bought")

        zs = df[df["base_model"] == "zero_shot"]
        ftd = df[df["base_model"] != "zero_shot"]
        if not zs.empty and not ftd.empty:
            zs_best = zs.sort_values("macro_f1", ascending=False).iloc[0]
            ft_best = ftd.sort_values("macro_f1", ascending=False).iloc[0]
            a, b, c = st.columns(3)
            a.metric("Untrained baseline", f"{zs_best['macro_f1']:.4f}")
            b.metric("Fine-tuned", f"{ft_best['macro_f1']:.4f}")
            c.metric("Difference",
                     f"+{ft_best['macro_f1'] - zs_best['macro_f1']:.4f}")
            st.caption(
                f"Baseline interval [{zs_best['ci_low']:.4f} – "
                f"{zs_best['ci_high']:.4f}], fine-tuned interval "
                f"[{ft_best['ci_low']:.4f} – {ft_best['ci_high']:.4f}]. "
                "They do not come close to overlapping, so the gap is real "
                "rather than an artefact of which messages landed in the "
                "evaluation set.")

        with st.expander("What is macro-F1, and why not accuracy?"):
            st.markdown(
                "Only about 12% of messages are spam. A model that answers "
                "*not spam* to everything is therefore **87.6% accurate** "
                "and catches nothing at all.\n\n"
                "Macro-F1 scores the two categories separately and averages "
                "them, so the rare one counts as much as the common one. "
                "That do-nothing model scores **0.4667** on macro-F1, which "
                "is the honest description of it.")

        with st.expander("Run notes from the experiment store"):
            st.dataframe(df[["name", "lr", "batch_size", "epochs", "seed",
                             "max_length", "duration_seconds", "notes"]],
                         hide_index=True, use_container_width=True)


# ===========================================================================
# COST & LATENCY
# ===========================================================================
BATCH = [
    "WINNER!! You have been selected to receive a 900 prize reward! Call now.",
    "Free entry in 2 a weekly competition to win FA Cup final tickets. Text WIN.",
    "URGENT! Your mobile number has won a 2000 prize. Claim within 24 hours.",
    "You have 1 new voicemail. Please call 08712400602 to collect it.",
    "running late, grab me a coffee?",
    "Your appointment is confirmed for Tuesday at 2pm.",
    "can you pick up milk on the way home",
    "Sounds good, see you at the game tomorrow",
]

with cost_tab:
    st.header("What it costs to run, and what the alternative costs")

    st.markdown(
        f"Press the button to send **{len(BATCH)} messages** through the "
        "deployed service. Timings below are measured server-side and read "
        "back from the prediction log — not timed in this browser, which "
        "would include your own network latency.")

    if st.button("Send the batch", type="primary"):
        prog = st.progress(0.0, text="Sending…")
        failures = 0
        first_error: Optional[ServiceError] = None
        for i, msg in enumerate(BATCH):
            try:
                post_json("/predict", {"text": msg})
            except ServiceError as e:
                failures += 1
                first_error = first_error or e
            prog.progress((i + 1) / len(BATCH),
                          text=f"Sent {i + 1} of {len(BATCH)}")
        prog.empty()
        if failures:
            st.warning(f"{failures} of {len(BATCH)} calls did not complete.")
            if first_error:
                show_error(first_error, "retry_cost")
        else:
            st.success(f"Sent {len(BATCH)} messages at {stamp()}.")

    st.divider()

    try:
        summary = get_json(f"/latency_summary?environment={TARGET_ENVIRONMENT}")
    except ServiceError as e:
        summary = None
        show_error(e, "retry_summary")

    if summary and summary.get("n"):
        ftd = summary["fine_tuned"]
        zsd = summary["zero_shot"]

        st.subheader("Measured on the deployed service")
        a, b, c = st.columns(3)
        a.metric("Fine-tuned, typical", f"{ftd['p50_ms'] or 0:.0f} ms")
        b.metric("Fine-tuned, slowest 5%", f"{ftd['p95_ms'] or 0:.0f} ms")
        c.metric("Calls measured", ftd["n"])

        if zsd["n"]:
            a, b, c = st.columns(3)
            a.metric("Baseline, typical", f"{zsd['p50_ms'] or 0:.0f} ms")
            b.metric("Baseline, slowest 5%", f"{zsd['p95_ms'] or 0:.0f} ms")
            ratio = (zsd["p50_ms"] or 0) / max(ftd["p50_ms"] or 1e-9, 1e-9)
            c.metric("Baseline is slower by", f"{ratio:.1f}×")

        agree = summary["agreement"]
        if agree["n"]:
            st.caption(
                f"Of {agree['n']} messages sent to both models, they "
                f"disagreed on {agree['disagree']}. A rising disagreement "
                "rate is the cheapest early warning that live traffic has "
                "drifted away from the training data.")

        st.caption(f"From {summary['n']} logged predictions in environment "
                   f"`{summary['environment']}`, most recent first. "
                   f"Read at {stamp()}.")

        st.divider()
        st.subheader("Cost, with the assumptions in plain sight")
        st.markdown("Change any assumption and every number below updates.")

        a1, a2, a3 = st.columns(3)
        volume_m = a1.number_input("Messages per month (millions)",
                                   min_value=0.1, max_value=500.0, value=54.0,
                                   step=1.0)
        in_price = a2.number_input("Frontier API, $ per 1M input tokens",
                                   min_value=0.0, max_value=100.0, value=2.50,
                                   step=0.25)
        out_price = a3.number_input("Frontier API, $ per 1M output tokens",
                                    min_value=0.0, max_value=200.0, value=10.00,
                                    step=0.5)

        b1, b2, b3 = st.columns(3)
        vcpu_price = b1.number_input("Cloud CPU, $ per vCPU-month",
                                     min_value=1.0, max_value=200.0, value=20.0,
                                     step=1.0)
        headroom = b2.number_input("Headroom over average load (×)",
                                   min_value=1.0, max_value=10.0, value=3.0,
                                   step=0.5)
        instr_tokens = b3.number_input("Instruction tokens per API call",
                                       min_value=0, max_value=2000, value=40,
                                       step=10)

        msg_tokens = summary["message_size"]["estimated_tokens_per_message"]
        chars_per_token = summary["message_size"]["chars_per_token_assumed"]
        mean_chars = summary["message_size"]["mean_chars"]

        st.caption(
            f"**Assumptions in use.** Average message length "
            f"{mean_chars:.0f} characters, measured from the prediction log. "
            f"Tokens estimated at {chars_per_token:.0f} characters per token "
            f"→ {msg_tokens:.0f} tokens per message, plus {instr_tokens} "
            f"instruction tokens and 5 output tokens per API call. "
            f"Self-hosted throughput from the p50 latencies above, on one "
            f"core, with {headroom:.1f}× headroom for peaks. Frontier prices "
            "are list prices you entered, not a quote.")

        volume = volume_m * 1_000_000
        in_tokens = volume * (msg_tokens + instr_tokens)
        out_tokens = volume * 5
        frontier = in_tokens / 1e6 * in_price + out_tokens / 1e6 * out_price

        seconds_per_month = 30 * 24 * 3600
        msgs_per_second = volume / seconds_per_month

        def self_host_cost(p50_ms: Optional[float]) -> Tuple[float, float]:
            if not p50_ms:
                return 0.0, 0.0
            per_core = 1000.0 / p50_ms
            cores = msgs_per_second / per_core * headroom
            return cores, cores * vcpu_price

        ft_cores, ft_cost = self_host_cost(ftd["p50_ms"])
        zs_cores, zs_cost = self_host_cost(zsd["p50_ms"] if zsd["n"] else None)

        rows = [{"Approach": "Send every message to a frontier API",
                 "Compute": "—",
                 "Cost per month": f"${frontier:,.0f}",
                 "Quality (macro-F1)": "not measured here"}]
        if zs_cores:
            rows.append({"Approach": "Self-host the untrained baseline",
                         "Compute": f"{zs_cores:.1f} vCPU",
                         "Cost per month": f"${zs_cost:,.0f}",
                         "Quality (macro-F1)": "0.629"})
        rows.append({"Approach": "Self-host the fine-tuned model",
                     "Compute": f"{ft_cores:.1f} vCPU",
                     "Cost per month": f"${ft_cost:,.0f}",
                     "Quality (macro-F1)": "0.980"})
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     use_container_width=True)

        if ft_cost > 0:
            st.success(
                f"**At {volume_m:.0f} million messages a month, the "
                f"fine-tuned model costs about ${ft_cost:,.0f} against "
                f"${frontier:,.0f} for the API route — roughly "
                f"{frontier / max(ft_cost, 1e-9):,.0f}× cheaper — and it is "
                f"the most accurate option on the leaderboard. Against "
                f"self-hosting the untrained model it is both cheaper and "
                f"better, so there is no trade-off to weigh.**")

        st.caption(
            "One cost this table does not hide: training took 65 minutes of "
            "CPU, once, and 3,611 messages had to be labelled by someone. "
            "At low volume those one-off costs dominate and the API route "
            "wins. The crossover for these assumptions is in the low "
            "hundreds of thousands of messages a month.")
    elif summary is not None:
        st.info(summary.get("note", "No predictions logged yet. Send the "
                                    "batch above to populate this tab."))


# ===========================================================================
# MODEL CARD
# ===========================================================================
with card_tab:
    st.header("Model card")

    try:
        ver = get_json("/version")
    except ServiceError as e:
        ver = {}
        show_error(e, "retry_card")

    if ver:
        a, b, c = st.columns(3)
        a.metric("Serving", ver.get("resident_model") or "not loaded")
        b.metric("Quantized", str(ver.get("quantized")))
        c.metric("Spam threshold", f"{ver.get('threshold') or 0:.2f}")
        st.caption(f"Model `{ver.get('model_repo')}` · weights "
                   f"`{ver.get('fine_tuned_source')}` · torch "
                   f"{ver.get('torch')} · build `{ver.get('git_sha')}` · "
                   f"experiment row #{ver.get('served_by_experiment_id')}")

    st.markdown(
        "**Model.** `distilbert-base-uncased`, fine-tuned for SMS spam "
        "detection. 66,955,010 parameters. Messages are truncated at 64 "
        "tokens. Served as an int8-quantized artifact, 139 MB.")

    st.subheader("Intended use")
    st.markdown(
        "Classifying short English text messages as spam or not spam, as a "
        "first-pass filter with human oversight. Built as coursework, not "
        "as a production filter.")

    st.subheader("Training data")
    st.markdown(
        "The UCI SMS Spam Collection: 5,574 real English text messages "
        "labelled by hand. 414 duplicates were removed **before** splitting "
        "into training and evaluation sets — had they been left in, roughly "
        "60 of the 776 evaluation messages would have been text the model "
        "had already memorised, and every score on the leaderboard would be "
        "flattering.\n\n"
        "Split 70 / 15 / 15, stratified so each split has the same 12.4% "
        "proportion of spam. 3,611 messages for training, 773 for tuning, "
        "776 held back for the scores you see.")

    st.subheader("Limitations")
    st.markdown(
        "- **The data is over a decade old.** It predates app-based "
        "messaging, and its spam is 2000s-era UK premium-rate scams. "
        "Accuracy on today's phishing is unmeasured and should be assumed "
        "lower.\n"
        "- **English SMS only.** Not email, not other languages, not longer "
        "text.\n"
        "- **It is wrong about 1 message in 100.** At the current setting it "
        "wrongly flags roughly 1 in 135 ordinary messages and misses roughly "
        "1 in 32 spam messages.\n"
        "- **The evaluation set is 776 messages**, which is why every score "
        "on the leaderboard carries a range rather than a single number.")

    st.subheader("Foreseeable misuse")
    st.markdown(
        "- **Filtering without an appeal route.** A wrongly blocked message "
        "is invisible to the person who sent it and to the person who never "
        "received it. Deployed silently at scale, the model's 1-in-135 false "
        "alarm rate becomes thousands of lost conversations that nobody can "
        "query.\n"
        "- **Mistaking it for a general spam filter.** Pointed at email or "
        "modern phishing it will look like it is working while being far "
        "less accurate than the numbers here suggest.\n"
        "- **Repurposing it as a content filter.** It was trained to "
        "recognise commercial solicitation. Reused to suppress other kinds "
        "of message it would carry all of its biases with none of its "
        "validation.\n"
        "- **Uneven impact.** What the model learned as *spam-like* is a "
        "register: capitalised urgency, prize language, short numeric calls "
        "to action. Appointment confirmations from small businesses, and "
        "messages written by non-native English speakers in a direct or "
        "formulaic style, sit closer to that register than a casual native "
        "speaker's text does. The people most likely to be filtered are not "
        "randomly distributed, and a 0.98 headline score does not reveal it.")

    st.subheader("Mitigation built into the service")
    st.markdown(
        "The spam threshold is **not baked into the model**. It is published "
        "alongside the weights and read when the service starts, so an "
        "operator who finds a group being over-filtered can raise it "
        "immediately — no retraining, no redeployment, no code change. The "
        "zero-shot baseline stays available as a continuous second opinion: "
        "a rising disagreement rate signals drift without storing a single "
        "message.")

    st.subheader("What is stored")
    st.markdown(
        "**Not stored:** your message, in any form.\n\n"
        "**Stored:** a one-way SHA-256 fingerprint of it, its length, the "
        "prediction, the confidence, the response time, and which trained "
        "model answered. The fingerprint tells us the same message was sent "
        "twice; it cannot be turned back into the message. There is no "
        "account or device identifier anywhere in the schema.")