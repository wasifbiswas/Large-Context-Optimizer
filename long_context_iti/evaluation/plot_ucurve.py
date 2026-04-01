"""Plot position-wise U-curve for baseline, probing, ITI, and rerank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot U-curve style results.")
    parser.add_argument("--accuracy-json", type=Path, required=True)
    parser.add_argument("--probe-eval-json", type=Path, default=None)
    parser.add_argument("--output-pdf", type=Path, required=True)
    parser.add_argument("--title", type=str, default="Long-context performance by position")
    return parser.parse_args()


def extract_curve(block: Optional[Dict[str, object]]) -> Optional[Dict[int, float]]:
    if not block:
        return None
    bp = block.get("by_position", {})
    if not isinstance(bp, dict):
        return None
    curve = {int(k): float(v.get("em", 0.0)) for k, v in bp.items()}
    return curve if curve else None


def plot_curve(ax, curve: Dict[int, float], label: str, color: str) -> None:
    xs = sorted(curve.keys())
    ys = [curve[x] for x in xs]
    ax.plot(xs, ys, marker="o", label=label, color=color)


def probe_peak_curve(probe_eval: Dict[str, Any]) -> Dict[int, float]:
    # Use l* per-position probe accuracy as the red line (paper-style reference).
    l_star = str(int(probe_eval.get("l_star", 1)))
    pa = probe_eval.get("probing_accuracy", {})
    layer_block = pa.get(l_star, {}) if isinstance(pa, dict) else {}
    return {int(k): float(v) for k, v in layer_block.items()}


def main() -> None:
    args = parse_args()

    with args.accuracy_json.open("r", encoding="utf-8") as handle:
        acc = json.load(handle)

    baseline = extract_curve(acc.get("baseline"))
    iti = extract_curve(acc.get("iti"))
    rerank = extract_curve(acc.get("rerank"))

    probe_curve = None
    if args.probe_eval_json and args.probe_eval_json.exists():
        with args.probe_eval_json.open("r", encoding="utf-8") as handle:
            probe_eval = json.load(handle)
        probe_curve = probe_peak_curve(probe_eval)

    fig, ax = plt.subplots(figsize=(9, 5))
    if baseline:
        plot_curve(ax, baseline, "Generation (baseline)", "#1f77b4")
    if probe_curve:
        plot_curve(ax, probe_curve, "Probing peak layer", "#d62728")
    if iti:
        plot_curve(ax, iti, "ITI-corrected generation", "#2ca02c")
    if rerank:
        plot_curve(ax, rerank, "Probe rerank", "#9467bd")

    ax.set_xlabel("Gold position")
    ax.set_ylabel("Exact match")
    ax.set_title(args.title)
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_ylim(0.0, 1.0)

    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output_pdf)
    print(f"Saved figure: {args.output_pdf}")


if __name__ == "__main__":
    main()
