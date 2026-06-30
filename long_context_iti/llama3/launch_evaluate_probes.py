"""Launcher to run `probing/evaluate_probes.py` using `llama3/config.py`.

Usage: python launch_evaluate_probes.py -- [ARGS forwarded to probing/evaluate_probes.py]
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    this = Path(__file__).resolve()
    llama3_dir = this.parent
    project_root = str(this.parent.parent)

    sys.path.insert(0, str(llama3_dir))
    if project_root not in sys.path:
        sys.path.insert(1, project_root)

    if "--" in sys.argv:
        idx = sys.argv.index("--")
        forwarded = sys.argv[idx + 1 :]
    else:
        forwarded = sys.argv[1:]

    sys.argv = ["probing.evaluate_probes"] + forwarded
    runpy.run_module("probing.evaluate_probes", run_name="__main__")


if __name__ == "__main__":
    main()
