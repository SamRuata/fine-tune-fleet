"""Upload the pre-quantized model to the Hub.

Quantizing inside the service was the plan until it met the memory ceiling:
`quantize_dynamic` holds the fp32 module and the new int8 module at the same
time, so a 268 MB model needs ~407 MB plus the torch runtime to convert.
That is over Render's 512 MB and the worker is killed mid-request.

Doing the conversion here, once, on a machine with memory, and shipping the
result means the service never holds float32 weights at all.

The cost of this choice, stated plainly: a pickled module is tied to the
torch and transformers versions that wrote it. Both are pinned in
api/requirements.txt, and api/main.py falls back to the fp32-and-quantize
path if the artifact will not load, so a version drift degrades to slow
rather than broken.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

INT8_PICKLE = Path("checkpoints") / "best_int8.pt"


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload the int8 model")
    ap.add_argument("--repo-id", default="")
    ap.add_argument("--filename", default="best_int8.pt")
    args = ap.parse_args()

    load_dotenv()
    repo_id = args.repo_id or os.environ.get("HF_REPO_ID", "")
    token = os.environ.get("HF_TOKEN", "")
    if not repo_id or not token:
        print("set HF_REPO_ID and HF_TOKEN in .env")
        return 1
    if not INT8_PICKLE.exists():
        print(f"no {INT8_PICKLE} -- run src.quantize first")
        return 1

    from huggingface_hub import HfApi

    mb = INT8_PICKLE.stat().st_size / 1e6
    print(f"uploading {INT8_PICKLE} ({mb:.1f} MB) -> {repo_id}/{args.filename}")
    HfApi(token=token).upload_file(
        path_or_fileobj=str(INT8_PICKLE),
        path_in_repo=args.filename,
        repo_id=repo_id,
        repo_type="model",
        commit_message="int8 dynamic-quantized module for 512 MB serving")
    print(f"done: https://huggingface.co/{repo_id}/blob/main/{args.filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())