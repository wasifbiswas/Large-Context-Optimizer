"""Baseline generation without ITI intervention."""

from __future__ import annotations

import argparse
import ctypes
import time
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import BATCH_SIZE, DATASETS_DIR, DTYPE, MODELS, set_global_seed


UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
DOC_PATTERN = re.compile(r"\[Document\s+(\d+)\]\s*\n", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline generation.")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--model", choices=list(MODELS.keys()), required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--cpu-ram-utilization",
        
        type=float,
        default=None,
        help="Optional fraction of system RAM to expose for CPU offload via max_memory (e.g., 0.9).",
    )
    parser.add_argument(
        "--gpu-max-memory-gib",
        type=float,
        default=None,
        help="Optional GPU memory cap in GiB for device 0 when using device_map=auto.",
    )
    parser.add_argument(
        "--offload-folder",
        type=Path,
        default=None,
        help="Optional folder for model offload files.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def total_system_ram_gib() -> float:
    if sys.platform.startswith("win"):
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return float(mem.ullTotalPhys) / (1024.0 ** 3)
        raise RuntimeError("Unable to query system RAM on Windows")

    pages = os.sysconf("SC_PHYS_PAGES") # pyright: ignore[reportAttributeAccessIssue]
    page_size = os.sysconf("SC_PAGE_SIZE") # pyright: ignore[reportAttributeAccessIssue]
    return float(pages * page_size) / (1024.0 ** 3)


def build_max_memory(args: argparse.Namespace) -> Dict[object, str]:
    max_memory: Dict[object, str] = {}

    if args.gpu_max_memory_gib is not None:
        if args.gpu_max_memory_gib <= 0:
            raise ValueError("--gpu-max-memory-gib must be > 0")
        max_memory[0] = f"{int(math.floor(args.gpu_max_memory_gib))}GiB"

    if args.cpu_ram_utilization is not None:
        if not (0.0 < args.cpu_ram_utilization <= 0.98):
            raise ValueError("--cpu-ram-utilization must be in (0, 0.98]")
        total_gib = total_system_ram_gib()
        target_gib = max(4, int(math.floor(total_gib * args.cpu_ram_utilization)))
        max_memory["cpu"] = f"{target_gib}GiB"

    return max_memory


def load_model_and_tokenizer(model_alias: str, args: argparse.Namespace):
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=DTYPE,
        bnb_4bit_use_double_quant=True,
    )
    model_name = MODELS[model_alias]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    force_gpu = os.environ.get("FORCE_GPU", "0") == "1"
    device_map = "auto"
    if force_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("FORCE_GPU=1 but CUDA is not available")
        device_map = {"": 0}
        print("FORCE_GPU=1 -> using cuda:0 for baseline generation")

    model_kwargs = {
        "quantization_config": quant_config,
        "dtype": DTYPE,
        "device_map": device_map,
    }

    max_memory = build_max_memory(args)
    if max_memory:
        model_kwargs["max_memory"] = max_memory
        print(f"Using max_memory={max_memory}")

    if args.offload_folder is not None:
        args.offload_folder.mkdir(parents=True, exist_ok=True)
        model_kwargs["offload_folder"] = str(args.offload_folder)
        print(f"Using offload_folder={args.offload_folder}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs,
    )
    model.eval()
    return model, tokenizer


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def simple_extract_prediction(task: str, text: str) -> str:
    if task == "kvpairs":
        labeled = re.search(r"(?:answer|output)\s*:\s*([0-9a-fA-F\-]{36})", text, flags=re.IGNORECASE)
        if labeled:
            return labeled.group(1).strip()
        any_uuid = UUID_PATTERN.search(text)
        if any_uuid:
            return any_uuid.group(0).strip()

    s = text.strip().splitlines()[0].strip() if text.strip() else ""
    if not s:
        return ""
    # Keep UUIDs/short answers clean.
    s = re.sub(r"^Answer\s*:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def split_mdqa_documents(prompt: str) -> Tuple[str, List[Tuple[int, str]], str]:
    marker = "Question:"
    q_idx = prompt.find(marker)
    if q_idx == -1:
        return prompt, [], ""

    pre = prompt[:q_idx]
    suf = prompt[q_idx:]
    docs: List[Tuple[int, str]] = []
    matches = list(DOC_PATTERN.finditer(pre))
    if not matches:
        return pre, [], suf

    for i, m in enumerate(matches):
        doc_id = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(pre)
        body = pre[start:end].strip()
        docs.append((doc_id, body))

    prefix = pre[: matches[0].start()]
    return prefix, docs, suf


def tokenize_overlap(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


def infer_kvpairs_source_index(prompt: str) -> Optional[int]:
    pairs_header = "Key-Value Pairs:"
    query_header = "Query Key:"
    p_idx = prompt.find(pairs_header)
    q_idx = prompt.find(query_header)
    if p_idx == -1 or q_idx == -1 or q_idx <= p_idx:
        return None

    pairs_block = prompt[p_idx + len(pairs_header) : q_idx]
    query_line = prompt[q_idx + len(query_header) :].splitlines()[0].strip()
    query_key = query_line.strip().strip("`")
    if not query_key:
        return None

    pair_lines = [ln.strip() for ln in pairs_block.splitlines() if ln.strip()]
    for idx, line in enumerate(pair_lines, start=1):
        key = re.split(r"\s*[:=\-]>\s*", line, maxsplit=1)[0].strip()
        if key == query_key:
            return idx
    return None


def infer_mdqa_source_doc(prompt: str, answer_text: str) -> Tuple[Optional[int], Optional[int], bool]:
    _, docs, suffix = split_mdqa_documents(prompt)
    if not docs:
        return None, None, False

    q_match = re.search(r"Question\s*:\s*(.+?)(?:\n|$)", suffix, flags=re.IGNORECASE | re.DOTALL)
    question = q_match.group(1).strip() if q_match else ""
    q_tokens = tokenize_overlap(question)
    a_tokens = tokenize_overlap(answer_text)

    best_doc: Optional[int] = None
    best_score = -1.0
    middle_best_doc: Optional[int] = None
    middle_best_score = -1.0

    for doc_id, body in docs:
        d_tokens = tokenize_overlap(body)
        score_q = float(len(q_tokens & d_tokens))
        score_a = float(len(a_tokens & d_tokens))
        score = score_q + 2.0 * score_a

        if score > best_score:
            best_score = score
            best_doc = doc_id

        if 10 <= doc_id <= 20:
            if score > middle_best_score:
                middle_best_score = score
                middle_best_doc = doc_id

    # Explicit middle-context secondary scan: prefer middle doc when its score ties the global best.
    if middle_best_doc is not None and middle_best_score >= best_score:
        best_doc = middle_best_doc

    return best_doc, middle_best_doc, True


def infer_source_index(task: str, prompt: str, answer_text: str) -> Tuple[Optional[int], Optional[int], bool]:
    if task == "kvpairs":
        src = infer_kvpairs_source_index(prompt)
        return src, None, False
    return infer_mdqa_source_doc(prompt, answer_text)


def build_structured_prediction(source_index: Optional[int], answer_text: str) -> str:
    source_token = str(source_index) if source_index is not None else "UNKNOWN"
    return f"SOURCE_INDEX: {source_token}\nANSWER: {answer_text.strip()}"


def batched(items: List[Dict[str, object]], n: int) -> Iterable[List[Dict[str, object]]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    records = list(iter_jsonl(args.input_jsonl))
    if not records:
        raise RuntimeError(f"No input records found: {args.input_jsonl}")

    resume_count = 0
    
    if args.output_jsonl.exists():
        with args.output_jsonl.open("r", encoding="utf-8") as f:
            resume_count = sum(1 for _ in f)

    print(f"Resuming from record {resume_count}")

    records = records[resume_count:]
    print(f"Remaining records: {len(records)}")
    
    model, tokenizer = load_model_and_tokenizer(args.model, args)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    processed_count = resume_count
    total_records = resume_count + len(records)
    
    with args.output_jsonl.open("a", encoding="utf-8") as out:
        with torch.inference_mode():
            for batch in batched(records, max(1, args.batch_size)):
                prompts = [str(r["prompt"]) for r in batch]
                tokenize_kwargs = {
                    "return_tensors": "pt",
                    "padding": True,
                    "truncation": args.max_input_tokens is not None,
                }
                if args.max_input_tokens is not None:
                    tokenize_kwargs["max_length"] = args.max_input_tokens
                enc = tokenizer(prompts, **tokenize_kwargs)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                generation_kwargs = {
                    "max_new_tokens": args.max_new_tokens,
                    "do_sample": args.temperature > 0,
                    "pad_token_id": tokenizer.pad_token_id,
                }
                if args.temperature > 0:
                    generation_kwargs["temperature"] = max(args.temperature, 1e-5)

                gen = model.generate(
                    **enc,
                    **generation_kwargs,
                )

                prompt_len = enc["input_ids"].shape[1]

                decoded = tokenizer.batch_decode(
                    gen[:, prompt_len:],
                    skip_special_tokens=True
)
 
                for rec, continuation in zip(batch, decoded):
                    answer_only = simple_extract_prediction(args.task, continuation)
                    source_index, middle_scan_best_doc_id, middle_scan_performed = infer_source_index(
                        args.task,
                        str(rec.get("prompt", "")),
                        answer_only,
                    )
                    pred = build_structured_prediction(source_index, answer_only)
                    row = {
                        "task": rec.get("task", args.task),
                        "position": rec.get("position"),
                        "prompt": rec.get("prompt"),
                        "gold_value": rec.get("gold_value"),
                        "answer": rec.get("answer"),
                        "generated_text": continuation,
                        "prediction": pred,
                        "answer_only": answer_only,
                        "source_index": source_index,
                        "middle_scan_performed": middle_scan_performed,
                        "middle_scan_best_doc_id": middle_scan_best_doc_id,
                        "mode": "baseline",
                        "model": args.model,
                    }
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    
                    processed_count += 1

                    elapsed = time.time() - start_time

                    avg_sec_per_record = elapsed / max(processed_count - resume_count, 1)

                    remaining = total_records - processed_count

                    eta_hours = (remaining * avg_sec_per_record) / 3600

                    pct = 100.0 * processed_count / total_records

                    print(
                        f"\rProgress: {processed_count}/{total_records} "
                        f"({pct:.1f}%) | "
                        f"Remaining: {remaining} | "
                        f"ETA: {eta_hours:.1f}h",
                        end="",
                        flush=True,
                    )

    print(f"Saved baseline generations to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
