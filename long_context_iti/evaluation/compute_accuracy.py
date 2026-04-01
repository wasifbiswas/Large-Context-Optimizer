"""Compute generation accuracy by position for baseline/ITI/rerank outputs."""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import KV_POSITIONS, MDQA_POSITIONS


def as_int(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid bool for {field_name}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(value)
    raise ValueError(f"Cannot convert field {field_name} to int: {type(value).__name__}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute accuracy metrics by position.")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--baseline-jsonl", type=Path, required=True)
    parser.add_argument("--iti-jsonl", type=Path, default=None)
    parser.add_argument("--rerank-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--allow-missing-positions",
        action="store_true",
        help="Allow missing positions in evaluation files (default is strict and raises on missing).",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def extract_answer_text(pred: str) -> str:
    if not pred:
        return ""
    m = re.search(r"(?:^|\n)\s*ANSWER\s*:\s*(.+)", pred, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    first = pred.strip().splitlines()[0].strip() if pred.strip() else ""
    first = re.sub(r"^ANSWER\s*:\s*", "", first, flags=re.IGNORECASE)
    return first.strip()


def f1_score(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0

    common = 0
    g_counts: Dict[str, int] = {}
    for t in g_toks:
        g_counts[t] = g_counts.get(t, 0) + 1

    for t in p_toks:
        if g_counts.get(t, 0) > 0:
            common += 1
            g_counts[t] -= 1

    if common == 0:
        return 0.0
    precision = common / len(p_toks)
    recall = common / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def eval_file(path: Optional[Path], task: str) -> Optional[Dict[str, object]]:
    if path is None:
        return None

    per_position_em = defaultdict(list)
    per_position_f1 = defaultdict(list)
    em_scores = []
    f1_scores = []

    for row in iter_jsonl(path):
        pos = as_int(row["position"], "position")
        pred = extract_answer_text(str(row.get("prediction", "")))

        if task == "kvpairs":
            gold = str(row.get("gold_value", ""))
            em = float(pred.strip().lower() == gold.strip().lower())
            per_position_em[pos].append(em)
            em_scores.append(em)
        else:
            gold = str(row.get("answer", ""))
            em = exact_match(pred, gold)
            f1 = f1_score(pred, gold)
            per_position_em[pos].append(em)
            per_position_f1[pos].append(f1)
            em_scores.append(em)
            f1_scores.append(f1)

    if not per_position_em:
        return {
            "overall": {"count": 0, "em": 0.0, "f1": 0.0 if task == "mdqa" else None},
            "by_position": {},
        }

    by_position: Dict[str, Dict[str, float]] = {}
    for pos, vals in sorted(per_position_em.items()):
        block = {
            "count": int(len(vals)),
            "em": float(sum(vals) / max(1, len(vals))),
        }
        if task == "mdqa":
            f1_vals = per_position_f1.get(pos, [])
            block["f1"] = float(sum(f1_vals) / max(1, len(f1_vals)))
        by_position[str(pos)] = block

    result = {
        "overall": {
            "count": int(len(em_scores)),
            "em": float(sum(em_scores) / max(1, len(em_scores))),
        },
        "by_position": by_position,
    }

    if task == "mdqa":
        result["overall"]["f1"] = float(sum(f1_scores) / max(1, len(f1_scores)))

    return result


def expected_positions(task: str) -> list[int]:
    return list(KV_POSITIONS if task == "kvpairs" else MDQA_POSITIONS)


def validate_positions(block: Optional[Dict[str, object]], task: str, label: str) -> None:
    if block is None:
        return
    by_pos = block.get("by_position", {})
    observed = sorted(int(k) for k in by_pos.keys()) if isinstance(by_pos, dict) else []
    expected = sorted(expected_positions(task))
    missing = [p for p in expected if p not in observed]
    if missing:
        raise RuntimeError(
            f"{label} is missing expected positions {missing}. "
            f"Observed positions: {observed}"
        )


def main() -> None:
    args = parse_args()

    payload = {
        "task": args.task,
        "baseline": eval_file(args.baseline_jsonl, args.task),
        "iti": eval_file(args.iti_jsonl, args.task),
        "rerank": eval_file(args.rerank_jsonl, args.task),
    }

    if not args.allow_missing_positions:
        validate_positions(payload["baseline"], args.task, "baseline")
        validate_positions(payload["iti"], args.task, "iti")
        validate_positions(payload["rerank"], args.task, "rerank")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"Saved accuracy metrics to: {args.output_json}")


if __name__ == "__main__":
    main()
