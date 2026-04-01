"""Generate synthetic multi-document QA prompts for long-context evaluation.

This script supports:
1) TriviaQA via Hugging Face datasets
2) A local QA jsonl file (question/answer records)

Output format (JSONL):
{
  "prompt": str,
  "gold_doc_id": int,
  "answer": str,
  "position": int,
  "task": "mdqa"
}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from datasets import load_dataset

# Allow running as a script from data/ directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATASETS_DIR, MDQA_POSITIONS, NUM_PROMPTS_PER_POSITION, set_global_seed


@dataclass
class QARecord:
    question: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MDQA prompts as JSONL.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATASETS_DIR / "mdqa.jsonl",
        help="Output JSONL path.",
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
        default=MDQA_POSITIONS,
        help="1-indexed positions where the gold document is inserted.",
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        default=30,
        help="Total docs per prompt (1 gold + num_docs-1 distractors).",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["triviaqa", "local"],
        default="triviaqa",
        help="QA source type. Use --qa-jsonl with source=local.",
    )
    parser.add_argument(
        "--qa-jsonl",
        type=Path,
        default=None,
        help="Local QA jsonl file with fields question and answer.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split for triviaqa source.",
    )
    parser.add_argument(
        "--max-source-examples",
        type=int,
        default=5000,
        help="Max QA records loaded from source.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def format_document(doc_id: int, body: str) -> str:
    return f"[Document {doc_id}]\n{body.strip()}"


def format_mdqa_prompt(question: str, docs: Sequence[str]) -> str:
    lines = [
        "You are given multiple documents.",
        "Answer the question using only the provided documents.",
        "Return only the short answer.",
        "",
        "Documents:",
    ]
    lines.extend(docs)
    lines.extend(["", f"Question: {question}", "Answer:"])
    return "\n\n".join(lines)


def load_triviaqa_records(split: str, max_examples: int) -> List[QARecord]:
    ds = load_dataset("trivia_qa", "rc.nocontext", split=split)

    records: List[QARecord] = []
    for ex in ds:
        question = str(ex.get("question", "")).strip()
        if not question:
            continue

        answer_obj = ex.get("answer", {})
        aliases = answer_obj.get("aliases", []) if isinstance(answer_obj, dict) else []
        answer = ""
        if aliases:
            answer = str(aliases[0]).strip()
        elif isinstance(answer_obj, dict) and answer_obj.get("value"):
            answer = str(answer_obj["value"]).strip()

        if not answer:
            continue

        records.append(QARecord(question=question, answer=answer))
        if len(records) >= max_examples:
            break

    if not records:
        raise RuntimeError("No valid TriviaQA records were loaded.")

    return records


def load_local_records(path: Path, max_examples: int) -> List[QARecord]:
    if not path or not path.exists():
        raise FileNotFoundError("For source=local, provide an existing --qa-jsonl file.")

    records: List[QARecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            question = str(row.get("question", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if not question or not answer:
                continue
            records.append(QARecord(question=question, answer=answer))
            if len(records) >= max_examples:
                break

    if not records:
        raise RuntimeError("No valid records found in local QA jsonl.")

    return records


def load_records(args: argparse.Namespace) -> List[QARecord]:
    if args.source == "local":
        return load_local_records(args.qa_jsonl, args.max_source_examples)
    return load_triviaqa_records(args.split, args.max_source_examples)


def build_gold_doc(question: str, answer: str) -> str:
    return (
        f"This document contains factual context for the question: {question} "
        f"The correct short answer is {answer}."
    )


def build_distractor_doc(record: QARecord) -> str:
    return (
        f"Background context about a different question: {record.question} "
        f"A possible unrelated answer is {record.answer}."
    )


def choose_distractors(pool: Sequence[QARecord], avoid_idx: int, k: int) -> List[QARecord]:
    candidate_indices = [i for i in range(len(pool)) if i != avoid_idx]
    if len(candidate_indices) < k:
        raise ValueError("Not enough source records to sample distractor documents.")
    sampled_idx = random.sample(candidate_indices, k=k)
    return [pool[i] for i in sampled_idx]


def iter_records(records: Sequence[QARecord], num_docs: int, prompts_per_position: int, positions: Iterable[int]):
    if num_docs < 2:
        raise ValueError("num_docs must be at least 2")

    n = len(records)
    base_idx = 0

    for position in positions:
        if position < 1 or position > num_docs:
            raise ValueError(f"Position {position} is out of range for num_docs={num_docs}")

        for _ in range(prompts_per_position):
            q_idx = base_idx % n
            base_idx += 1

            qrec = records[q_idx]
            distractors = choose_distractors(records, avoid_idx=q_idx, k=num_docs - 1)

            gold_doc = build_gold_doc(qrec.question, qrec.answer)
            distractor_docs = [build_distractor_doc(d) for d in distractors]

            ordered_docs: List[str] = []
            d_idx = 0
            for doc_pos in range(1, num_docs + 1):
                if doc_pos == position:
                    ordered_docs.append(format_document(doc_pos, gold_doc))
                else:
                    ordered_docs.append(format_document(doc_pos, distractor_docs[d_idx]))
                    d_idx += 1

            yield {
                "prompt": format_mdqa_prompt(qrec.question, ordered_docs),
                "gold_doc_id": position,
                "answer": qrec.answer,
                "position": position,
                "task": "mdqa",
            }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    records = load_records(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    total = args.prompts_per_position * len(args.positions)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in iter_records(
            records=records,
            num_docs=args.num_docs,
            prompts_per_position=args.prompts_per_position,
            positions=args.positions,
        ):
            handle.write(json.dumps(row) + "\n")

    print(f"Wrote {total} MDQA prompts to: {args.output}")


if __name__ == "__main__":
    main()
