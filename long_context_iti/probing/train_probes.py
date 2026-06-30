"""Train linear probes on extracted per-layer embeddings.

The script expects memmap files and metadata produced by extraction/extract_embeddings.py.
It trains one logistic regression probe per layer across all selected positions.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    EMBEDDINGS_DIR,
    KV_POSITIONS,
    MDQA_POSITIONS,
    NUM_LAYERS,
    PROBE_RUNS,
    set_global_seed,
)


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    rem = int(seconds % 60)
    return f"{minutes}m {rem}s"


def fmt_hhmmss(seconds: float) -> str:
    s = max(0, int(seconds))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"


def as_int(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid bool for {field_name}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(value)
    raise ValueError(f"Cannot convert field {field_name} to int: {type(value).__name__}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train per-layer probing classifiers.")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--model", choices=sorted(NUM_LAYERS.keys()), required=True)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "probes")
    parser.add_argument("--positions", type=int, nargs="+", default=None)
    parser.add_argument("--max-prompts-per-position", type=int, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--runs", type=int, default=PROBE_RUNS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument(
        "--backend",
        choices=["auto", "sklearn", "torch"],
        default="auto",
        help="Probe training backend. 'sklearn' is CPU-only; 'torch' can run on CUDA.",
    )
    parser.add_argument(
        "--torch-epochs",
        type=int,
        default=200,
        help="Epochs for torch backend when solver='adamw'.",
    )
    parser.add_argument(
        "--torch-lr",
        type=float,
        default=5e-3,
        help="Learning rate for torch backend when solver='adamw'.",
    )
    parser.add_argument(
        "--torch-solver",
        choices=["lbfgs", "adamw"],
        default="lbfgs",
        help="Optimization method for torch backend.",
    )
    parser.add_argument(
        "--generation-layer-json",
        type=Path,
        default=None,
        help="Optional causal JSON with layer_flip_rate for generation-by-layer comparison.",
    )
    parser.add_argument(
        "--live-gap-png",
        type=Path,
        default=None,
        help="Path for live PNG: probing peak accuracy vs generation accuracy across layers.",
    )
    return parser.parse_args()


def load_generation_layer_curve(path: Path | None, num_layers: int) -> Dict[int, float]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw = payload.get("layer_flip_rate", {})
    if not isinstance(raw, dict):
        return {}
    out: Dict[int, float] = {}
    for k, v in raw.items():
        try:
            layer = int(k)
            if 1 <= layer <= num_layers:
                out[layer] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def choose_generation_layer_json(task: str, cli_path: Path | None) -> Path | None:
    if cli_path is not None:
        return cli_path
    candidates = [
        PROJECT_ROOT / "results" / f"causal_{task}_verify_full_fix.json",
        PROJECT_ROOT / "results" / f"causal_{task}_verify.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def save_live_gap_plot(
    output_png: Path,
    num_layers: int,
    probe_layer_accuracy: Dict[int, float],
    generation_layer_accuracy: Dict[int, float],
    completed_layers: int,
) -> None:
    xs = list(range(1, num_layers + 1))
    probe_vals = [probe_layer_accuracy.get(i, np.nan) for i in xs]
    gen_vals = [generation_layer_accuracy.get(i, np.nan) for i in xs]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(xs, probe_vals, marker="o", color="#d62728", label="Probing peak accuracy")
    if any(not np.isnan(v) for v in gen_vals):
        ax.plot(xs, gen_vals, marker="o", color="#1f77b4", label="Generation accuracy")

    ax.axvline(completed_layers, linestyle="--", color="#444444", linewidth=1.2, label=f"completed={completed_layers}")
    ax.set_title("Know-but-don't-tell gap over layers")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300)
    plt.close(fig)


def load_meta(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_memmap(path: Path, num_rows: int, num_layers: int, hidden_size: int, storage_format: str) -> np.ndarray:
    if storage_format == "bfloat16":
        dtype = np.dtype("bfloat16")
    elif storage_format == "bfloat16_uint16":
        dtype = np.dtype(np.uint16)
    else:
        raise ValueError(f"Unsupported storage_format: {storage_format}")

    mmap = np.memmap(path, mode="r", dtype=dtype, shape=(num_rows, num_layers, hidden_size))

    if storage_format == "bfloat16":
        return np.asarray(mmap, dtype=np.float32)

    # Raw bf16 bits stored in uint16 -> reinterpret as float32 via torch-free conversion.
    u16 = np.asarray(mmap, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def read_layer_memmap(path: Path, num_rows: int, hidden_size: int, storage_format: str) -> np.ndarray:
    if storage_format == "bfloat16":
        dtype = np.dtype("bfloat16")
        mmap = np.memmap(path, mode="r", dtype=dtype, shape=(num_rows, hidden_size))
        return np.asarray(mmap, dtype=np.float32)
    if storage_format == "bfloat16_uint16":
        mmap = np.memmap(path, mode="r", dtype=np.uint16, shape=(num_rows, hidden_size))
        u16 = np.asarray(mmap, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    raise ValueError(f"Unsupported storage_format: {storage_format}")


def storage_itemsize(storage_format: str) -> int:
    if storage_format == "bfloat16":
        return np.dtype("bfloat16").itemsize
    if storage_format == "bfloat16_uint16":
        return np.dtype(np.uint16).itemsize
    raise ValueError(f"Unsupported storage_format: {storage_format}")


def validate_memmap_size(path: Path, expected_bytes: int) -> None:
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Memmap size mismatch for {path}: expected {expected_bytes} bytes "
            f"from metadata, got {actual_bytes} bytes. Verify or regenerate the embedding metadata/files."
        )


def get_positions(task: str, positions: List[int] | None) -> List[int]:
    if positions is not None:
        return positions
    return KV_POSITIONS if task == "kvpairs" else MDQA_POSITIONS


def collect_dataset_index(
    embeddings_dir: Path,
    model: str,
    task: str,
    positions: List[int],
    num_layers: int,
    max_prompts_per_position: int | None,
) -> Tuple[List[Dict[str, object]], List[int]]:
    entries: List[Dict[str, object]] = []

    present_positions: List[int] = []

    missing_positions: List[int] = []

    for pos in positions:
        stem = f"{model}_{task}_pos{pos}"
        meta_path = embeddings_dir / f"{stem}.meta.json"
        mmap_path = embeddings_dir / f"{stem}.mmap"

        if not meta_path.exists():
            missing_positions.append(pos)
            continue

        meta = load_meta(meta_path)
        storage_layout = str(meta.get("storage_layout", "legacy_3d"))
        if storage_layout != "per_layer_mmap" and not mmap_path.exists():
            missing_positions.append(pos)
            continue
        n = as_int(meta["num_prompts"], "num_prompts")
        num_layers_meta = as_int(meta["num_layers"], "num_layers")
        hidden_size = as_int(meta["hidden_size"], "hidden_size")
        storage_format = str(meta["storage_format"])

        if num_layers_meta != num_layers:
            raise ValueError(
                f"Layer count mismatch for {stem}: expected {num_layers}, got {num_layers_meta}"
            )

        n_use = min(n, max_prompts_per_position) if max_prompts_per_position is not None else n

        layer_files = meta.get("layer_files", [])
        itemsize = storage_itemsize(storage_format)
        if storage_layout == "per_layer_mmap":
            if not isinstance(layer_files, list) or len(layer_files) != num_layers:
                raise ValueError(f"Invalid per-layer metadata for {stem}")
            layer_paths = [embeddings_dir / str(name) for name in layer_files]
            for lp in layer_paths:
                if not lp.exists():
                    raise FileNotFoundError(f"Missing layer memmap: {lp}")
                validate_memmap_size(lp, n * hidden_size * itemsize)
        else:
            layer_paths = []
            validate_memmap_size(mmap_path, n * num_layers * hidden_size * itemsize)

        present_positions.append(pos)
        entries.append(
            {
                "position": pos,
                "n_use": n_use,
                "num_layers": num_layers_meta,
                "hidden_size": hidden_size,
                "storage_format": storage_format,
                "storage_layout": storage_layout,
                "legacy_mmap_path": mmap_path,
                "layer_paths": layer_paths,
            }
        )

    if missing_positions:
        raise FileNotFoundError(
            "Missing embedding artifacts for positions: "
            f"{sorted(missing_positions)}. Extraction must produce all requested positions."
        )

    if not entries:
        raise FileNotFoundError(
            "No embedding files found for requested task/model/positions. "
            "Run extraction first."
        )
    return entries, present_positions


def load_layer_dataset(entries: List[Dict[str, object]], layer_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    for e in entries:
        pos = int(e["position"])
        n_use = int(e["n_use"])
        hidden_size = int(e["hidden_size"])
        storage_format = str(e["storage_format"])
        storage_layout = str(e["storage_layout"])

        if storage_layout == "per_layer_mmap":
            layer_paths = e["layer_paths"]
            assert isinstance(layer_paths, list)
            x_pos = read_layer_memmap(Path(layer_paths[layer_idx]), n_use, hidden_size, storage_format)
        else:
            legacy_path = Path(str(e["legacy_mmap_path"]))
            num_layers = int(e["num_layers"])
            full = read_memmap(legacy_path, n_use, num_layers, hidden_size, storage_format)
            x_pos = full[:, layer_idx, :]

        x_parts.append(x_pos.astype(np.float32))
        y_parts.append(np.full((x_pos.shape[0],), pos, dtype=np.int32))

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    return x, y


def train_for_layer(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    runs: int,
    max_iter: int,
    c_value: float,
    seed: int,
    backend: str,
    torch_epochs: int,
    torch_lr: float,
    torch_solver: str,
    torch_device: torch.device,
) -> Dict[str, Any]:
    run_results: List[Dict[str, object]] = []
    probes: List[Dict[str, np.ndarray]] = []

    for run_idx in range(runs):
        random_state = seed + run_idx
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        if backend == "sklearn":
            clf = LogisticRegression(
                max_iter=max_iter,
                solver="lbfgs",
                C=c_value,
                random_state=random_state,
                n_jobs=None,
            )
            clf.fit(x_train, y_train)

            y_pred = clf.predict(x_test)
            acc = float(accuracy_score(y_test, y_pred))

            probe_coef = clf.coef_.astype(np.float32)
            probe_intercept = clf.intercept_.astype(np.float32)
            probe_classes = clf.classes_.astype(np.int32)
        else:
            torch.manual_seed(random_state)
            classes = np.unique(y_train)
            class_to_idx = {int(c): i for i, c in enumerate(classes.tolist())}

            y_train_idx = np.array([class_to_idx[int(v)] for v in y_train], dtype=np.int64)
            y_test_idx = np.array([class_to_idx[int(v)] for v in y_test], dtype=np.int64)

            x_train_t = torch.from_numpy(x_train).to(torch_device, dtype=torch.float32)
            y_train_t = torch.from_numpy(y_train_idx).to(torch_device)
            x_test_t = torch.from_numpy(x_test).to(torch_device, dtype=torch.float32)

            model = torch.nn.Linear(x_train.shape[1], len(classes), bias=True).to(torch_device)
            loss_fn = torch.nn.CrossEntropyLoss()
            weight_decay = 0.0 if c_value <= 0 else 1.0 / c_value

            if torch_solver == "lbfgs":
                optimizer = torch.optim.LBFGS(
                    model.parameters(),
                    lr=1.0,
                    max_iter=max_iter,
                    line_search_fn="strong_wolfe",
                )

                def closure():
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x_train_t)
                    loss = loss_fn(logits, y_train_t)
                    if weight_decay > 0:
                        l2 = 0.5 * sum((p ** 2).sum() for p in model.parameters())
                        loss = loss + weight_decay * l2
                    loss.backward()
                    return loss

                optimizer.step(closure)
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=torch_lr, weight_decay=weight_decay)
                model.train()
                for _ in range(torch_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x_train_t)
                    loss = loss_fn(logits, y_train_t)
                    loss.backward()
                    optimizer.step()

            model.eval()
            with torch.inference_mode():
                logits_test = model(x_test_t)
                pred_idx_t = torch.argmax(logits_test, dim=1)
                y_pred = classes[pred_idx_t.cpu().numpy()]
                acc = float(np.mean(pred_idx_t.cpu().numpy() == y_test_idx))

            probe_coef = model.weight.detach().cpu().numpy().astype(np.float32)
            probe_intercept = model.bias.detach().cpu().numpy().astype(np.float32)
            probe_classes = classes.astype(np.int32)

        run_results.append(
            {
                "run": run_idx,
                "seed": random_state,
                "accuracy": acc,
                "test_size": int(y_test.shape[0]),
            }
        )

        probes.append(
            {
                "coef": probe_coef,
                "intercept": probe_intercept,
                "classes": probe_classes,
            }
        )

    accuracies = np.array([r["accuracy"] for r in run_results], dtype=np.float32)
    best_idx = int(np.argmax(accuracies))

    best_probe = probes[best_idx]

    # Probe-conditioned ITI direction: mean(correctly predicted) - mean(incorrectly predicted).
    logits_all = x @ best_probe["coef"].T + best_probe["intercept"]
    pred_all = best_probe["classes"][np.argmax(logits_all, axis=1)]
    correct_mask = pred_all == y
    wrong_mask = ~correct_mask

    if not np.any(correct_mask) or not np.any(wrong_mask):
        raise RuntimeError(
            "Cannot compute v_probe because all samples are either correct or incorrect. "
            "Verify probing labels/embeddings."
        )

    v_probe = x[correct_mask].mean(axis=0) - x[wrong_mask].mean(axis=0)
    if np.isnan(v_probe).any():
        raise RuntimeError("v_probe contains NaN")
    v_norm = float(np.linalg.norm(v_probe))
    if v_norm <= 1e-6:
        raise RuntimeError("v_probe is near zero")
    v_probe = (v_probe / v_norm).astype(np.float32)

    return {
        "runs": run_results,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "best_run_index": best_idx,
        "best_probe": best_probe,
        "v_probe": v_probe,
        "v_probe_norm": v_norm,
    }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    positions = get_positions(args.task, args.positions)
    num_layers = NUM_LAYERS[args.model]

    dataset_entries, present_positions = collect_dataset_index(
        embeddings_dir=args.embeddings_dir,
        model=args.model,
        task=args.task,
        positions=positions,
        num_layers=num_layers,
        max_prompts_per_position=args.max_prompts_per_position,
    )

    x_mid, y_mid = load_layer_dataset(dataset_entries, num_layers // 2)
    unique_labels = np.unique(y_mid)
    if len(unique_labels) != len(present_positions):
        raise RuntimeError(
            f"Expected {len(present_positions)} classes, got {len(unique_labels)}: {unique_labels.tolist()}"
        )

    if len(present_positions) >= 2:
        p_lo, p_hi = min(present_positions), max(present_positions)
        mean_lo = x_mid[y_mid == p_lo].mean(axis=0)
        mean_hi = x_mid[y_mid == p_hi].mean(axis=0)
        mean_diff = float(np.linalg.norm(mean_lo - mean_hi))
        if mean_diff <= 0.1:
            print(
                f"[warn] Position means similar at layer {num_layers // 2 + 1}: diff={mean_diff:.4f}."
            )

    print(f"Loaded dataset index across positions: {present_positions}")

    backend = args.backend
    if backend == "auto":
        backend = "torch" if torch.cuda.is_available() else "sklearn"

    force_gpu = os.environ.get("FORCE_GPU", "0") == "1"
    if backend == "torch":
        if torch.cuda.is_available():
            torch_device = torch.device("cuda:0")
        else:
            if force_gpu:
                raise RuntimeError("FORCE_GPU=1 but CUDA is unavailable for torch probe training")
            torch_device = torch.device("cpu")
    else:
        torch_device = torch.device("cpu")

    print(
        "Training config: "
        f"task={args.task}, model={args.model}, layers={num_layers}, "
        f"runs_per_layer={args.runs}, test_size={args.test_size}, max_iter={args.max_iter}, C={args.c}, "
        f"backend={backend}, device={torch_device}"
    )
    print("Early-layer priority enabled: training layers in ascending order (1 -> N).")

    gap_png = (
        args.live_gap_png
        if args.live_gap_png is not None
        else args.output_dir / f"{args.model}_{args.task}_probe_vs_generation_layers.png"
    )
    gen_layer_json = choose_generation_layer_json(args.task, args.generation_layer_json)
    generation_curve = load_generation_layer_curve(gen_layer_json, num_layers) if gen_layer_json else {}
    probe_curve: Dict[int, float] = {}

    if gen_layer_json is not None and generation_curve:
        print(f"Using generation-layer curve from: {gen_layer_json}")
    else:
        print("No generation-layer curve found; live gap plot will include probing curve only.")

    summary: Dict[str, Any] = {
        "model": args.model,
        "task": args.task,
        "positions": present_positions,
        "num_samples": int(sum(int(e["n_use"]) for e in dataset_entries)),
        "num_layers": num_layers,
        "runs": args.runs,
        "layers": {},
    }

    train_start = time.perf_counter()
    print(f"Starting probe training for {num_layers} layers...")
    print(f"[TRAINING PROGRESS: 0%] | [ESTIMATED TIME REMAINING: {fmt_hhmmss(0)}]")

    for layer in range(num_layers):
        layer_1based = layer + 1
        layer_start = time.perf_counter()
        elapsed_before = layer_start - train_start

        if layer > 0:
            avg_per_layer = elapsed_before / layer
            eta_seconds = avg_per_layer * (num_layers - layer)
            print(
                f"Training layer {layer_1based}/{num_layers} | "
                f"elapsed={fmt_duration(elapsed_before)} | eta={fmt_duration(eta_seconds)}"
            )
            progress_pct = int((layer / num_layers) * 100)
            print(
                f"[TRAINING PROGRESS: {progress_pct}%] | "
                f"[ESTIMATED TIME REMAINING: {fmt_hhmmss(eta_seconds)}]"
            )
        else:
            print(f"Training layer {layer_1based}/{num_layers} | elapsed=0.0s | eta=estimating...")
            print("[TRAINING PROGRESS: 0%] | [ESTIMATED TIME REMAINING: 00:00:00]")

        x_layer, y_layer = load_layer_dataset(dataset_entries, layer)
        layer_result = train_for_layer(
            x=x_layer,
            y=y_layer,
            test_size=args.test_size,
            runs=args.runs,
            max_iter=args.max_iter,
            c_value=args.c,
            seed=args.seed,
            backend=backend,
            torch_epochs=args.torch_epochs,
            torch_lr=args.torch_lr,
            torch_solver=args.torch_solver,
            torch_device=torch_device,
        )

        layer_std = float(np.std(x_layer, axis=0).mean())
        if layer_std < 1e-4:
            raise RuntimeError(
                f"Layer {layer + 1} embeddings are near-constant (mean std={layer_std:.6e})."
            )

        summary["layers"][str(layer + 1)] = {
            "mean_accuracy": layer_result["mean_accuracy"],
            "std_accuracy": layer_result["std_accuracy"],
            "embedding_mean_std": layer_std,
            "v_probe_norm": float(layer_result["v_probe_norm"]),
            "layer_train_seconds": float(time.perf_counter() - layer_start),
            "runs": layer_result["runs"],
        }

        probe_payload = {
            "model": args.model,
            "task": args.task,
            "layer": layer + 1,
            "positions": present_positions,
            "coef": layer_result["best_probe"]["coef"],
            "intercept": layer_result["best_probe"]["intercept"],
            "classes": layer_result["best_probe"]["classes"],
            "v_probe": layer_result["v_probe"],
            "mean_accuracy": layer_result["mean_accuracy"],
            "std_accuracy": layer_result["std_accuracy"],
            "best_run_index": layer_result["best_run_index"],
        }

        probe_path = args.output_dir / f"{args.model}_{args.task}_layer{layer + 1}.pkl"
        with probe_path.open("wb") as handle:
            pickle.dump(probe_payload, handle)

        layer_elapsed = time.perf_counter() - layer_start
        elapsed_total = time.perf_counter() - train_start
        avg_per_layer = elapsed_total / layer_1based
        remaining = num_layers - layer_1based
        eta_seconds = avg_per_layer * remaining
        probe_curve[layer_1based] = float(layer_result["mean_accuracy"])
        print(
            f"Completed layer {layer_1based}/{num_layers} | "
            f"mean_acc={layer_result['mean_accuracy']:.4f} | std_acc={layer_result['std_accuracy']:.4f} | "
            f"layer_time={fmt_duration(layer_elapsed)} | total_elapsed={fmt_duration(elapsed_total)} | "
            f"eta={fmt_duration(eta_seconds)}"
        )
        print(
            f"[TRAINING PROGRESS: {int((layer_1based / num_layers) * 100)}%] | "
            f"[ESTIMATED TIME REMAINING: {fmt_hhmmss(eta_seconds)}]"
        )

        # Refresh the know-but-don't-tell monitoring graph after each layer batch.
        save_live_gap_plot(
            output_png=gap_png,
            num_layers=num_layers,
            probe_layer_accuracy=probe_curve,
            generation_layer_accuracy=generation_curve,
            completed_layers=layer_1based,
        )
        print(f"Updated live gap plot: {gap_png}")

    summary_path = args.output_dir / f"{args.model}_{args.task}_probe_training_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    total_train_seconds = time.perf_counter() - train_start
    print(f"Saved summary: {summary_path}")
    print(f"Probe training finished in {fmt_duration(total_train_seconds)}")
    print("[TRAINING PROGRESS: 100%] | [ESTIMATED TIME REMAINING: 00:00:00]")


if __name__ == "__main__":
    main()
