"""Generate Llama3 figures from already-available artifacts.

This script intentionally does not fabricate unavailable MDQA, ablation, or
causal data. It creates the KVPairs figures that can be supported by existing
Llama3 artifacts and writes a blocker report for the remaining publication
figures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np


DPI = 300
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PROBES_DIR = PROJECT_ROOT / "probing" / "probes"


def read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def em_curve(block: Optional[Dict[str, object]]) -> Dict[int, float]:
    if not block:
        return {}
    by_position = block.get("by_position", {})
    if not isinstance(by_position, dict):
        return {}
    out: Dict[int, float] = {}
    for key, value in by_position.items():
        if isinstance(value, dict):
            out[int(key)] = float(value.get("em", 0.0))
    return out


def save_position_plot(
    curves: Dict[str, Dict[int, float]],
    out_png: Path,
    title: str,
    ylabel: str,
) -> None:
    colors = {
        "Baseline": "#1f77b4",
        "ITI": "#2ca02c",
        "Probe l*": "#d62728",
    }
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for label, curve in curves.items():
        if not curve:
            continue
        xs = sorted(curve)
        ys = [curve[x] for x in xs]
        ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.5, label=label, color=colors.get(label))

    ax.set_title(title)
    ax.set_xlabel("Gold position")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def save_probe_layer_plot(probe_eval: Dict[str, object], out_png: Path) -> None:
    layer_mean = probe_eval.get("layer_mean_accuracy", {})
    if not isinstance(layer_mean, dict) or not layer_mean:
        raise RuntimeError("Probe eval is missing layer_mean_accuracy")

    layers = sorted(int(k) for k in layer_mean)
    values = [float(layer_mean[str(layer)]) for layer in layers]
    l_star = int(probe_eval["l_star"])

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(layers, values, marker="o", linewidth=1.8, markersize=4.5, color="#d62728", label="Probe accuracy")
    ax.axvline(l_star, linestyle="--", linewidth=1.2, color="#333333", label=f"l* = {l_star}")
    ax.set_title("Llama3 KVPairs Probing Accuracy Per Layer")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Held-out accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def save_probe_heatmap(probe_eval: Dict[str, object], out_png: Path) -> None:
    probing_accuracy = probe_eval.get("probing_accuracy", {})
    positions = [int(p) for p in probe_eval.get("positions", [])]
    if not isinstance(probing_accuracy, dict) or not positions:
        raise RuntimeError("Probe eval is missing probing_accuracy or positions")

    layers = sorted(int(k) for k in probing_accuracy)
    heat = np.full((len(layers), len(positions)), np.nan, dtype=np.float32)
    for row_idx, layer in enumerate(layers):
        layer_block = probing_accuracy.get(str(layer), {})
        if not isinstance(layer_block, dict):
            continue
        for col_idx, pos in enumerate(positions):
            heat[row_idx, col_idx] = float(layer_block.get(str(pos), np.nan))

    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    im = ax.imshow(heat, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Llama3 KVPairs Probe Accuracy Heatmap")
    ax.set_xlabel("Gold position")
    ax.set_ylabel("Transformer layer")
    ax.set_xticks(range(len(positions)), [str(p) for p in positions], rotation=45)
    ax.set_yticks(range(0, len(layers), 4), [str(layers[i]) for i in range(0, len(layers), 4)])
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Accuracy")
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def main() -> None:
    output_dir = RESULTS_DIR / "figures_llama"
    output_dir.mkdir(parents=True, exist_ok=True)

    accuracy_path = RESULTS_DIR / "accuracy_kvpairs_llama3_smoke.json"
    probe_eval_path = PROBES_DIR / "llama3_kvpairs_probe_eval.json"
    if not accuracy_path.exists():
        raise FileNotFoundError(f"Missing KVPairs accuracy JSON: {accuracy_path}")
    if not probe_eval_path.exists():
        raise FileNotFoundError(f"Missing KVPairs probe eval JSON: {probe_eval_path}")

    accuracy = read_json(accuracy_path)
    probe_eval = read_json(probe_eval_path)

    baseline_curve = em_curve(accuracy.get("baseline") if isinstance(accuracy.get("baseline"), dict) else None)
    iti_curve = em_curve(accuracy.get("iti") if isinstance(accuracy.get("iti"), dict) else None)
    l_star = str(int(probe_eval["l_star"]))
    probe_curve = {
        int(k): float(v)
        for k, v in probe_eval.get("probing_accuracy", {}).get(l_star, {}).items()
    }

    save_position_plot(
        curves={"Baseline": baseline_curve, "ITI": iti_curve},
        out_png=output_dir / "accuracy_vs_position.png",
        title="Llama3 KVPairs Accuracy vs Position",
        ylabel="Exact match",
    )
    save_probe_layer_plot(probe_eval, output_dir / "probing_accuracy_per_layer.png")
    save_position_plot(
        curves={"Baseline": baseline_curve, "Probe l*": probe_curve, "ITI": iti_curve},
        out_png=output_dir / "u_curve_comparison.png",
        title="Llama3 KVPairs U-Curve Comparison",
        ylabel="Accuracy / exact match",
    )
    save_probe_heatmap(probe_eval, output_dir / "probing_accuracy_heatmap.png")

    live_gap = PROBES_DIR / "llama3_kvpairs_probe_vs_generation_layers.png"
    if live_gap.exists():
        shutil.copy2(live_gap, output_dir / "probe_vs_generation_layers.png")

    summary = {
        "model": "llama3",
        "task": "kvpairs",
        "accuracy_json": str(accuracy_path.relative_to(PROJECT_ROOT)),
        "probe_eval_json": str(probe_eval_path.relative_to(PROJECT_ROOT)),
        "baseline_overall_em": accuracy.get("baseline", {}).get("overall", {}).get("em"),
        "iti_overall_em": accuracy.get("iti", {}).get("overall", {}).get("em"),
        "l_star": int(probe_eval["l_star"]),
        "l_star_overall_accuracy": float(probe_eval["l_star_overall_accuracy"]),
        "delta": float(probe_eval["delta"]),
        "generated_figures": [
            "accuracy_vs_position.png",
            "probing_accuracy_per_layer.png",
            "u_curve_comparison.png",
            "probing_accuracy_heatmap.png",
            "probe_vs_generation_layers.png" if live_gap.exists() else None,
        ],
    }
    summary["generated_figures"] = [x for x in summary["generated_figures"] if x]
    with (output_dir / "llama3_kvpairs_results_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    blocked = {
        "not_generated": {
            "f1_score_vs_position.png": {
                "missing_input": "Llama3 MDQA accuracy JSON with F1 scores",
                "required_stage": "Run Llama3 MDQA baseline/ITI/rerank generation and compute_accuracy.py",
            },
            "alpha_delta_heatmap.png": {
                "missing_input": "Llama3 ablation accuracy JSON files under results/ablation",
                "required_stage": "Run Llama3 alpha/delta ablation jobs and compute_accuracy.py",
            },
            "causal_effect_per_layer.png": {
                "missing_input": "Llama3 causal JSON with layer_flip_rate",
                "required_stage": "Run causal/causal_mediation.py on a Llama3 generation file with correct and wrong rows",
            },
        }
    }
    with (output_dir / "blocked_required_figures.json").open("w", encoding="utf-8") as handle:
        json.dump(blocked, handle, indent=2)

    print(f"Saved available Llama3 figures and summaries to: {output_dir}")


if __name__ == "__main__":
    main()
