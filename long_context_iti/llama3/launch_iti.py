"""Launcher to run the existing `iti/run_iti_generation.py` using the local
`llama3/config.py` without modifying the main project files.

Usage: python launch_iti.py -- [ARGS forwarded to iti/run_iti_generation.py]

This script prepends the local llama3 folder to `sys.path` so when the
original code does `import config` it will load the Llama-specific config
defined here. Then it runs the original module as __main__.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def preflight_checks(llama3_dir: Path) -> None:
    # Import local config to check settings without modifying project files
    sys.path.insert(0, str(llama3_dir))
    try:
        import config as local_config  # type: ignore
    except Exception:
        # If importing fails, give a helpful message and continue; the real
        # module import will surface errors when running.
        print("Warning: could not import llama3 config for preflight checks")
        return

    model = getattr(local_config, "MODELS", {}).get("llama3")
    if not model or "Llama-3" in str(model) and "meta-llama" in str(model):
        # Best-effort check: require user to replace placeholder if present
        if str(model).startswith("meta-llama/Llama-3-1b"):
            print("Note: `MODELS['llama3']` is the default placeholder; please set it to your HF repo-id or local path in long_context_iti/llama3/config.py")

    default_device = getattr(local_config, "DEFAULT_DEVICE", "cuda")
    if default_device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                print("Warning: CUDA not available. Launcher will still attempt to run but performance may be poor.")
        except Exception:
            print("Warning: torch not importable; please ensure your environment can import torch if you plan to use CUDA.")

    # If model looks like an HF repo-id (contains a slash) ensure HF token exists
    if isinstance(model, str) and "/" in model:
        if not os.environ.get("HUGGINGFACE_HUB_TOKEN") and not os.environ.get("HF_HOME"):
            print("Warning: model appears to be a HF repo-id and no HUGGINGFACE_HUB_TOKEN or HF_HOME env var detected. You may need to login or set a token to access private weights.")


def main() -> None:
    this = Path(__file__).resolve()
    llama3_dir = this.parent
    project_root = str(this.parent.parent)

    preflight_checks(llama3_dir)

    # Put llama3 dir first so our `config` shadows the project's config when imported
    sys.path.insert(0, str(llama3_dir))
    # Ensure project root is on sys.path so imports like `iti.*` work
    if project_root not in sys.path:
        sys.path.insert(1, project_root)

    # Forward remaining args to the target module
    # Expect call like: python launch_iti.py -- --task kvpairs --model llama3 ...
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        forwarded = sys.argv[idx + 1 :]
    else:
        # If no -- provided, forward everything except the launcher name
        forwarded = sys.argv[1:]

    sys.argv = ["iti.run_iti_generation"] + forwarded

    # Run the original module in __main__ so it behaves like a script
    runpy.run_module("iti.run_iti_generation", run_name="__main__")


if __name__ == "__main__":
    main()
