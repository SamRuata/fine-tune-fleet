"""Reading the corpus back out of Supabase, and the tokenization contract.

Everything downstream -- the baseline, the fine-tuning runs, the evaluation,
the tests -- goes through this module, so every experiment sees identical
text, identical labels and identical truncation. A comparison between two
models is only meaningful if the only thing that differed was the model.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

LABEL_NAMES = ["ham", "spam"]
N_CLASSES = 2

# Chosen from the measured distribution, not guessed: p95 is 54 tokens and
# p99 is 76, so a 64-token window truncates 1.5% of the corpus. Doubling it
# to 128 would rescue 72 messages and cost roughly twice the training time.
MAX_LENGTH = 64

BASE_MODEL = "distilbert-base-uncased"


def fetch_split(client, split: str, page: int = 1000
                ) -> Tuple[List[str], List[int]]:
    """Read one split out of Supabase, paginated.

    PostgREST caps a response at 1,000 rows. Without explicit ranges a
    3,611-row training split silently becomes 1,000 rows and every metric
    below is quietly wrong.
    """
    texts: List[str] = []
    labels: List[int] = []
    start = 0
    while True:
        res = (client.table("documents")
               .select("text,label")
               .eq("split", split)
               .order("id")
               .range(start, start + page - 1)
               .execute())
        rows = res.data or []
        texts.extend(r["text"] for r in rows)
        labels.extend(int(r["label"]) for r in rows)
        if len(rows) < page:
            break
        start += page
    return texts, labels


def load_all(client) -> Dict[str, Tuple[List[str], List[int]]]:
    return {s: fetch_split(client, s)
            for s in ("train", "validation", "test")}


def tokenizer(name: str = BASE_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def encode(tok, texts: List[str], max_length: int = MAX_LENGTH):
    """Tokenize without padding: the collator pads each batch to its own
    longest member, and at a median of 19 tokens that is most of the speed.
    """
    return tok(texts, truncation=True, max_length=max_length)