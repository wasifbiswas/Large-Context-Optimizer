"""Generate synthetic long-context key-value retrieval prompts.

Output format (JSONL):
{
  "prompt": str,
  "gold_id": str,
  "gold_value": str,
  "position": int,
  "task": "kvpairs"
}
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# Allow running as a script from the data/ directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATASETS_DIR, KV_POSITIONS, NUM_PROMPTS_PER_POSITION, set_global_seed

UUIDPair = Tuple[str, str]


def make_uuid_pair() -> UUIDPair:
    return str(uuid.uuid4()), str(uuid.uuid4())


def build_pairs_with_gold(num_pairs: int, gold_position: int) -> Tuple[List[UUIDPair], UUIDPair]:
    """Create exactly num_pairs pairs with one gold pair at a 1-indexed position."""
    if gold_position < 1 or gold_position > num_pairs:
        raise ValueError(f"gold_position must be in [1, {num_pairs}], got {gold_position}")

    gold_pair = make_uuid_pair()
    distractors = [make_uuid_pair() for _ in range(num_pairs - 1)]

    ordered_pairs: List[UUIDPair] = []
    distractor_index = 0
    for idx in range(1, num_pairs + 1):
        if idx == gold_position:
            ordered_pairs.append(gold_pair)
        else:
            ordered_pairs.append(distractors[distractor_index])
            distractor_index += 1

    return ordered_pairs, gold_pair


def format_kvprompt(pairs: Sequence[UUIDPair], query_key: str) -> str:
    """Format a retrieval prompt close to the standard key-value long-context setup."""
    lines = [
        "You are given a long list of key-value pairs.",
        "Find the value for the queried key.",
        "Return only the value string and nothing else.",
        "",
        "Key-Value Pairs:",
    ]

    for k, v in pairs:
        lines.append(f"{k}: {v}")

    lines.extend([
        "",
        f"Query Key: {query_key}",
        "Answer:",
    ])

    return "\n".join(lines)


def iter_records(num_pairs: int, prompts_per_position: int, positions: Iterable[int]):
    for position in positions:
        for _ in range(prompts_per_position):
            pairs, gold_pair = build_pairs_with_gold(num_pairs=num_pairs, gold_position=position)
            gold_key, gold_value = gold_pair
            yield {
                "prompt": format_kvprompt(pairs, gold_key),
                "gold_id": gold_key,
                "gold_value": gold_value,
                "position": position,
                "task": "kvpairs",
            }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate kv-pairs prompts as JSONL.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATASETS_DIR / "kvpairs.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=100,
        help="Number of key-value pairs per prompt.",
    )
    parser.add_argument(
        "--prompts-per-position",
        type=int,
        default=NUM_PROMPTS_PER_POSITION,
        help="Number of prompts to generate per position.",
    )
    parser.add_argument(
        "--positions",
        type=int,
        nargs="+",
        default=KV_POSITIONS,
        help="1-indexed positions where the gold pair is inserted.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    total = args.prompts_per_position * len(args.positions)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in iter_records(
            num_pairs=args.num_pairs,
            prompts_per_position=args.prompts_per_position,
            positions=args.positions,
        ):
            handle.write(json.dumps(record) + "\n")

    print(f"Wrote {total} kv-pairs prompts to: {args.output}")


if __name__ == "__main__":
    main()
