"""Generate required PNG figures for ITI project evaluation.

Outputs (all 300 DPI):
- accuracy_vs_position.png
- probing_accuracy_per_layer.png
- u_curve_comparison.png
- f1_score_vs_position.png
- alpha_delta_heatmap.png
- causal_effect_per_layer.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


DPI = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate required result PNGs.")
    parser.add_argument("--accuracy-mdqa", type=Path, required=True)
    parser.add_argument("--accuracy-kvpairs", type=Path, required=True)
    parser.add_argument("--probe-eval-mdqa", type=Path, required=True)
    parser.add_argument("--probe-eval-kvpairs", type=Path, required=True)
    parser.add_argument("--ablation-glob-dir", type=Path, required=True)
    parser.add_argument("--causal-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def em_curve(block: Dict[str, object]) -> Dict[int, float]:
    by_pos = block.get("by_position", {})
    if not isinstance(by_pos, dict):
        return {}
    return {int(k): float(v.get("em", 0.0)) for k, v in by_pos.items() if isinstance(v, dict)}


def f1_curve(block: Dict[str, object]) -> Dict[int, float]:
    by_pos = block.get("by_position", {})
    if not isinstance(by_pos, dict):
        return {}
    return {int(k): float(v.get("f1", 0.0)) for k, v in by_pos.items() if isinstance(v, dict)}


def plot_multi_position(curves: List[Tuple[str, Dict[int, float], str]], title: str, ylabel: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, curve, color in curves:
        if not curve:
            continue
        xs = sorted(curve.keys())
        ys = [curve[x] for x in xs]
        ax.plot(xs, ys, marker="o", label=label, color=color)

    ax.set_xlabel("Position")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def plot_probe_accuracy_per_layer(probe_eval: Dict[str, object], out_png: Path) -> None:
    lm = probe_eval.get("layer_mean_accuracy", {})
    if not isinstance(lm, dict):
        raise RuntimeError("Invalid probe eval format: missing layer_mean_accuracy")

    layers = sorted(int(k) for k in lm.keys())
    vals = [float(lm[str(k)]) for k in layers]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(layers, vals, marker="o", color="#d62728", label="Probe accuracy")
    l_star = int(probe_eval.get("l_star", layers[0]))
    ax.axvline(l_star, linestyle="--", color="#444444", label=f"l*={l_star}")

    ax.set_xlabel("Layer")
    ax.set_ylabel("Accuracy")
    ax.set_title("Probing Accuracy Per Layer")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def plot_ablation_heatmap(ablation_dir: Path, out_png: Path) -> None:
    files = sorted(ablation_dir.glob("acc_mdqa_a*_d*.json"))
    if not files:
        raise RuntimeError(f"No ablation files found in {ablation_dir}")

    rows = [read_json(p) for p in files]
    alphas = sorted({float(r["alpha"]) for r in rows})
    deltas = sorted({float(r["delta"]) for r in rows})

    idx_a = {a: i for i, a in enumerate(alphas)}
    idx_d = {d: j for j, d in enumerate(deltas)}

    heat = np.full((len(alphas), len(deltas)), np.nan, dtype=np.float32)
    for r in rows:
        a = float(r["alpha"])
        d = float(r["delta"])
        base = float(r["baseline"]["overall"]["em"])
        iti = float(r["iti"]["overall"]["em"])
        heat[idx_a[a], idx_d[d]] = iti - base

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heat, origin="lower", aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(deltas)), [str(d) for d in deltas])
    ax.set_yticks(range(len(alphas)), [str(a) for a in alphas])
    ax.set_xlabel("delta")
    ax.set_ylabel("alpha")
    ax.set_title("ITI gain over baseline (EM)")

    for i in range(len(alphas)):
        for j in range(len(deltas)):
            if not np.isnan(heat[i, j]):
                ax.text(j, i, f"{heat[i, j]:+.3f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("EM improvement")
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def plot_causal(causal_json: Dict[str, object], out_png: Path) -> None:
    lfr = causal_json.get("layer_flip_rate", {})
    if not isinstance(lfr, dict) or not lfr:
        # Create an empty but informative plot if no rates are available.
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.text(0.5, 0.5, "No causal flip-rate data available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_png, dpi=DPI)
        plt.close(fig)
        return

    layers = sorted(int(k) for k in lfr.keys())
    vals = [float(lfr[str(k)]) for k in layers]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(layers, vals, marker="o", color="#2ca02c", label="Flip rate")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Flip rate")
    ax.set_title("Causal Effect Per Layer")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mdqa_acc = read_json(args.accuracy_mdqa)
    kv_acc = read_json(args.accuracy_kvpairs)
    mdqa_probe = read_json(args.probe_eval_mdqa)
    kv_probe = read_json(args.probe_eval_kvpairs)
    causal = read_json(args.causal_json)

    # 1) accuracy_vs_position.png (baseline vs ITI vs rerank)
    curves_acc = [
        ("Baseline", em_curve(mdqa_acc["baseline"]), "#1f77b4"),
        ("ITI", em_curve(mdqa_acc["iti"]), "#2ca02c"),
        ("Rerank", em_curve(mdqa_acc["rerank"]), "#9467bd"),
    ]
    plot_multi_position(
        curves=curves_acc,
        title="Accuracy vs Position (MDQA)",
        ylabel="Exact Match",
        out_png=args.output_dir / "accuracy_vs_position.png",
    )

    # 2) probing_accuracy_per_layer.png
    plot_probe_accuracy_per_layer(mdqa_probe, args.output_dir / "probing_accuracy_per_layer.png")

    # 3) u_curve_comparison.png
    probe_layer = str(int(kv_probe.get("l_star", 1)))
    probe_curve = {
        int(k): float(v)
        for k, v in kv_probe.get("probing_accuracy", {}).get(probe_layer, {}).items()
    }
    curves_u = [
        ("Generation (baseline)", em_curve(kv_acc["baseline"]), "#1f77b4"),
        ("Probing peak layer", probe_curve, "#d62728"),
        ("Generation (ITI)", em_curve(kv_acc["iti"]), "#2ca02c"),
    ]
    plot_multi_position(
        curves=curves_u,
        title="U-Curve Comparison (KVPairs)",
        ylabel="Exact Match",
        out_png=args.output_dir / "u_curve_comparison.png",
    )

    # 4) f1_score_vs_position.png
    curves_f1 = [
        ("Baseline F1", f1_curve(mdqa_acc["baseline"]), "#1f77b4"),
        ("ITI F1", f1_curve(mdqa_acc["iti"]), "#2ca02c"),
        ("Rerank F1", f1_curve(mdqa_acc["rerank"]), "#9467bd"),
    ]
    plot_multi_position(
        curves=curves_f1,
        title="F1 Score vs Position (MDQA)",
        ylabel="F1",
        out_png=args.output_dir / "f1_score_vs_position.png",
    )

    # 5) alpha_delta_heatmap.png
    plot_ablation_heatmap(args.ablation_glob_dir, args.output_dir / "alpha_delta_heatmap.png")

    # 6) causal_effect_per_layer.png
    plot_causal(causal, args.output_dir / "causal_effect_per_layer.png")

    print(f"Saved required figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
