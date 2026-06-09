"""Convenience runner to run extraction -> probe training -> ITI generation for Llama 3.1.

This script forwards args to each stage. Run with `--help` to see available
forwarding options. All forwarded args are passed unchanged to each underlying
script.

Usage example:
```bash
python launch_full_pipeline.py -- \
  --extract "--task kvpairs --model llama3 --input-jsonl data/datasets/kvpairs_verify.jsonl --positions 1 10 20 --batch-size 1" \
  --train "--model llama3 --task kvpairs --probe-dir probing/probes" \
  --iti "--task kvpairs --model llama3 --mode iti --input-jsonl data/datasets/kvpairs_verify.jsonl --output-jsonl results/iti_kvpairs_llama3.jsonl --alpha 2.0 --delta 0.5 --layer 16"
```
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_DIR = ROOT / "llama3"


def run_launcher(script_name: str, args_str: str) -> None:
    cmd = [sys.executable, str(LAUNCH_DIR / script_name), "--"]
    if args_str:
        # Allow user to pass a full shell-like argument string
        cmd += shlex.split(args_str)
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full Llama3 ITI pipeline stages")
    parser.add_argument("--extract", type=str, default="", help="Args forwarded to extract_embeddings.py")
    parser.add_argument("--train", type=str, default="", help="Args forwarded to probing/train_probes.py")
    parser.add_argument("--iti", type=str, default="", help="Args forwarded to iti/run_iti_generation.py")
    return parser.parse_args()


def preflight() -> None:
    # Check for common problems before launching long-running stages
    if not os.environ.get("HUGGINGFACE_HUB_TOKEN") and not os.environ.get("HF_HOME"):
        print("Warning: No HUGGINGFACE_HUB_TOKEN or HF_HOME set; HF model downloads may fail for private models.")
    try:
        import torch

        if not torch.cuda.is_available():
            print("Warning: CUDA not available; runs will be slow or run on CPU.")
    except Exception:
        print("Warning: torch import failed; ensure your Python env has torch installed.")


def main() -> None:
    args = parse_args()

    preflight()

    if args.extract:
        run_launcher("launch_extract_embeddings.py", args.extract)

    if args.train:
        run_launcher("launch_train_probes.py", args.train)

    if args.iti:
        run_launcher("launch_iti.py", args.iti)


if __name__ == "__main__":
    main()
