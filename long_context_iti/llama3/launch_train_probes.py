"""Launcher to run `probing/train_probes.py` using the local `llama3/config.py`.

Usage: python launch_train_probes.py -- [ARGS forwarded to probing/train_probes.py]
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

    default_device = getattr(local_config, "DEFAULT_DEVICE", "cuda")
    if default_device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                print("Warning: CUDA not available; probe training may be slow or run on CPU.")
        except Exception:
            print("Warning: torch not importable; ensure torch is installed for probe training.")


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

    sys.argv = ["probing.train_probes"] + forwarded
    runpy.run_module("probing.train_probes", run_name="__main__")


if __name__ == "__main__":
    main()
