"""Evaluate trained probes and select target layer/confidence threshold.

Outputs:
- probing_accuracy[layer][position] matrix
- best layer l* by mean held-out accuracy
- delta threshold from one-vs-rest ROC on l*
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, roc_curve
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import EMBEDDINGS_DIR, KV_POSITIONS, MDQA_POSITIONS, NUM_LAYERS, set_global_seed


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


def as_float(value: object, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Invalid bool for {field_name}")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        return float(value)
    raise ValueError(f"Cannot convert field {field_name} to float: {type(value).__name__}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate per-layer probes.")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--model", choices=sorted(NUM_LAYERS.keys()), required=True)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--probes-dir", type=Path, default=Path(__file__).resolve().parent / "probes")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "probes")
    parser.add_argument("--positions", type=int, nargs="+", default=None)
    parser.add_argument("--max-prompts-per-position", type=int, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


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


def get_positions(task: str, positions: List[int] | None) -> List[int]:
    if positions is not None:
        return positions
    return KV_POSITIONS if task == "kvpairs" else MDQA_POSITIONS


def load_layer_probe(probes_dir: Path, model: str, task: str, layer_1based: int) -> Dict[str, object]:
    path = probes_dir / f"{model}_{task}_layer{layer_1based}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Probe not found: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def collect_by_position(
    embeddings_dir: Path,
    model: str,
    task: str,
    positions: List[int],
    num_layers: int,
    max_prompts_per_position: int | None,
) -> Tuple[Dict[int, Dict[str, object]], int]:
    by_pos: Dict[int, Dict[str, object]] = {}
    hidden_size: int | None = None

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
        n_layers = as_int(meta["num_layers"], "num_layers")
        h = as_int(meta["hidden_size"], "hidden_size")
        storage_format = str(meta["storage_format"])

        if n_layers != num_layers:
            raise ValueError(f"Layer mismatch at position {pos}: {n_layers} vs {num_layers}")

        n_use = min(n, max_prompts_per_position) if max_prompts_per_position is not None else n
        layer_files = meta.get("layer_files", [])
        if storage_layout == "per_layer_mmap":
            if not isinstance(layer_files, list) or len(layer_files) != num_layers:
                raise ValueError(f"Invalid per-layer metadata for {stem}")
            layer_paths = [embeddings_dir / str(name) for name in layer_files]
            for lp in layer_paths:
                if not lp.exists():
                    raise FileNotFoundError(f"Missing layer memmap: {lp}")
        else:
            layer_paths = []

        by_pos[pos] = {
            "n_use": n_use,
            "num_layers": n_layers,
            "hidden_size": h,
            "storage_format": storage_format,
            "storage_layout": storage_layout,
            "legacy_mmap_path": mmap_path,
            "layer_paths": layer_paths,
        }
        hidden_size = h

    if missing_positions:
        raise FileNotFoundError(
            "Missing embedding artifacts for positions: "
            f"{sorted(missing_positions)}. Evaluation requires complete coverage."
        )

    if not by_pos:
        raise FileNotFoundError("No embeddings found for requested evaluation settings")

    assert hidden_size is not None
    return by_pos, hidden_size


def build_dataset(by_pos: Dict[int, Dict[str, object]], layer_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    for pos, info in by_pos.items():
        n_use = int(info["n_use"])
        hidden_size = int(info["hidden_size"])
        storage_format = str(info["storage_format"])
        storage_layout = str(info["storage_layout"])

        if storage_layout == "per_layer_mmap":
            layer_paths = info["layer_paths"]
            assert isinstance(layer_paths, list)
            x_pos = read_layer_memmap(Path(layer_paths[layer_idx]), n_use, hidden_size, storage_format)
        else:
            legacy_path = Path(str(info["legacy_mmap_path"]))
            num_layers = int(info["num_layers"]) # pyright: ignore[reportArgumentType]
            full = read_memmap(legacy_path, n_use, num_layers, hidden_size, storage_format)
            x_pos = full[:, layer_idx, :]

        x_parts.append(x_pos.astype(np.float32))
        y_parts.append(np.full((x_pos.shape[0],), pos, dtype=np.int32))

    x = np.concatenate(x_parts, axis=0).astype(np.float32)
    y = np.concatenate(y_parts, axis=0)
    return x, y


def best_roc_delta(confidence: np.ndarray, correct_flags: np.ndarray) -> Dict[str, float]:
    # Use Youden J to choose threshold that best separates correct vs incorrect.
    fpr, tpr, thresholds = roc_curve(correct_flags.astype(np.int32), confidence)
    j = tpr - fpr
    best_j = np.max(j)
    candidate_idx = np.where(np.isclose(j, best_j))[0]

    # Prefer finite thresholds over +inf to ensure ITI can trigger when scores are valid.
    finite_idx = [int(i) for i in candidate_idx if np.isfinite(thresholds[int(i)])]
    if finite_idx:
        # Among finite candidates, pick the highest threshold to keep precision conservative.
        best_idx = max(finite_idx, key=lambda i: float(thresholds[i]))
    else:
        best_idx = int(np.argmax(j))

    if not np.isfinite(thresholds[best_idx]):
        best_threshold = float(np.max(confidence) + 1e-6)
    else:
        best_threshold = float(thresholds[best_idx])

    return {
        "delta": best_threshold,
        "youden_j": float(j[best_idx]),
        "tpr": float(tpr[best_idx]),
        "fpr": float(fpr[best_idx]),
    }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    positions = get_positions(args.task, args.positions)
    num_layers = NUM_LAYERS[args.model]

    by_pos, _ = collect_by_position(
        embeddings_dir=args.embeddings_dir,
        model=args.model,
        task=args.task,
        positions=positions,
        num_layers=num_layers,
        max_prompts_per_position=args.max_prompts_per_position,
    )

    available_positions = sorted(by_pos.keys())

    accuracy_by_layer_position: Dict[str, Dict[str, float]] = {}
    layer_means: Dict[int, float] = {}

    lstar_eval_payload: Dict[str, Any] | None = None

    for layer in range(num_layers):
        layer_1based = layer + 1
        probe = load_layer_probe(args.probes_dir, args.model, args.task, layer_1based)

        coef = np.asarray(probe["coef"], dtype=np.float32)
        intercept = np.asarray(probe["intercept"], dtype=np.float32)
        classes = np.asarray(probe["classes"], dtype=np.int32)

        x, y = build_dataset(by_pos, layer)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=y,
        )

        logits = x_test @ coef.T + intercept
        probs = softmax(logits, axis=1)
        pred_indices = np.argmax(probs, axis=1)
        y_pred = classes[pred_indices]

        overall_acc = float(accuracy_score(y_test, y_pred))
        layer_means[layer_1based] = overall_acc

        pos_scores: Dict[str, float] = {}
        for pos in available_positions:
            mask = y_test == pos
            if np.any(mask):
                pos_scores[str(pos)] = float(np.mean(y_pred[mask] == y_test[mask]))
            else:
                pos_scores[str(pos)] = float("nan")

        accuracy_by_layer_position[str(layer_1based)] = pos_scores

        if lstar_eval_payload is None or overall_acc > as_float(lstar_eval_payload["overall_accuracy"], "overall_accuracy"):
            confidence = probs[np.arange(probs.shape[0]), pred_indices]
            correct_flags = (y_pred == y_test).astype(np.int32)
            roc_info = best_roc_delta(confidence, correct_flags)

            lstar_eval_payload = {
                "layer": layer_1based,
                "overall_accuracy": overall_acc,
                "delta": roc_info["delta"],
                "roc": roc_info,
            }

    assert lstar_eval_payload is not None

    output = {
        "model": args.model,
        "task": args.task,
        "positions": available_positions,
        "num_layers": num_layers,
        "probing_accuracy": accuracy_by_layer_position,
        "layer_mean_accuracy": {str(k): v for k, v in layer_means.items()},
        "l_star": as_int(lstar_eval_payload["layer"], "layer"),
        "l_star_overall_accuracy": as_float(lstar_eval_payload["overall_accuracy"], "overall_accuracy"),
        "delta": as_float(lstar_eval_payload["delta"], "delta"),
        "delta_selection": lstar_eval_payload["roc"],
    }

    output_path = args.output_dir / f"{args.model}_{args.task}_probe_eval.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"Saved evaluation: {output_path}")


if __name__ == "__main__":
    main()
