"""Launcher to run `extraction/extract_embeddings.py` using the local `llama3/config.py`.

Usage: python launch_extract_embeddings.py -- [ARGS forwarded to extraction/extract_embeddings.py]
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def preflight_checks(llama3_dir: Path) -> None:
    sys.path.insert(0, str(llama3_dir))
    try:
        import config as local_config  # type: ignore
    except Exception:
        print("Warning: could not import llama3 config for preflight checks")
        return

    model = getattr(local_config, "MODELS", {}).get("llama3")
    if isinstance(model, str) and "/" in model and not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
        print("Warning: HF model id detected and no HUGGINGFACE_HUB_TOKEN set; may fail to download private weights.")

    default_device = getattr(local_config, "DEFAULT_DEVICE", "cuda")
    if default_device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                print("Warning: CUDA not available; extraction may be slow or fall back to CPU.")
        except Exception:
            print("Warning: torch not importable; ensure torch is installed for GPU extraction.")


def main() -> None:
    this = Path(__file__).resolve()
    llama3_dir = this.parent
    project_root = str(this.parent.parent)

    preflight_checks(llama3_dir)

    sys.path.insert(0, str(llama3_dir))
    if project_root not in sys.path:
        sys.path.insert(1, project_root)

    if "--" in sys.argv:
        idx = sys.argv.index("--")
        forwarded = sys.argv[idx + 1 :]
    else:
        forwarded = sys.argv[1:]

    sys.argv = ["extraction.extract_embeddings"] + forwarded
    runpy.run_module("extraction.extract_embeddings", run_name="__main__")


if __name__ == "__main__":
    main()
