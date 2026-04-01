"""Analyze alpha/delta ablation runs and plot improvement heatmap.

Expected input files are accuracy jsons that include metadata fields:
- alpha
- delta
- baseline.overall.em
- iti.overall.em
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build alpha/delta ablation heatmap.")
    parser.add_argument("--input-glob", type=str, required=True, help="Glob to ablation accuracy json files")
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument("--title", type=str, default="ITI gain over baseline (EM)")
    return parser.parse_args()


def load_records(pattern: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for p in glob.glob(pattern):
        path = Path(p)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["_path"] = str(path)
        rows.append(payload)
    return rows


def as_float(value: object, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Invalid bool for {field_name}")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        return float(value)
    raise ValueError(f"Cannot convert field {field_name} to float: {type(value).__name__}")


def main() -> None:
    args = parse_args()
    rows_any = load_records(args.input_glob)
    rows: List[Dict[str, Any]] = [dict(r) for r in rows_any]
    if not rows:
        raise RuntimeError("No ablation accuracy files found for the given glob")

    alphas = sorted({as_float(r["alpha"], "alpha") for r in rows})
    deltas = sorted({as_float(r["delta"], "delta") for r in rows})

    heat = np.full((len(alphas), len(deltas)), np.nan, dtype=np.float32)

    idx_a = {a: i for i, a in enumerate(alphas)}
    idx_d = {d: j for j, d in enumerate(deltas)}

    for r in rows:
        baseline = r.get("baseline", {})
        iti = r.get("iti", {})
        if not isinstance(baseline, dict) or not isinstance(iti, dict):
            continue
        base_overall = baseline.get("overall", {})
        iti_overall = iti.get("overall", {})
        if not isinstance(base_overall, dict) or not isinstance(iti_overall, dict):
            continue

        a = as_float(r["alpha"], "alpha")
        d = as_float(r["delta"], "delta")
        baseline_em = as_float(base_overall.get("em", 0.0), "baseline.overall.em")
        iti_em = as_float(iti_overall.get("em", 0.0), "iti.overall.em")
        heat[idx_a[a], idx_d[d]] = iti_em - baseline_em

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heat, aspect="auto", origin="lower", cmap="RdYlGn")

    ax.set_xticks(range(len(deltas)), [str(d) for d in deltas])
    ax.set_yticks(range(len(alphas)), [str(a) for a in alphas])
    ax.set_xlabel("delta")
    ax.set_ylabel("alpha")
    ax.set_title(args.title)

    for i in range(len(alphas)):
        for j in range(len(deltas)):
            val = heat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("EM improvement")

    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output_png, dpi=180)
    print(f"Saved ablation heatmap: {args.output_png}")


if __name__ == "__main__":
    main()
