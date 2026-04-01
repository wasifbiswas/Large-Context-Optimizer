"""Layerwise causal mediation via activation patching.

For each selected pair (correct_prompt, wrong_prompt) with same position:
1) cache last-token hidden state from correct prompt at layer l
2) patch wrong prompt hidden state at layer l
3) measure answer flip rate toward gold
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DTYPE, MODELS, NUM_LAYERS, set_global_seed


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
    parser = argparse.ArgumentParser(description="Run causal mediation (activation patching).")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--model", choices=list(MODELS.keys()), required=True)
    parser.add_argument("--generation-jsonl", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=500)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def normalize_answer(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def extract_answer_text(pred: str) -> str:
    if not pred:
        return ""
    m = re.search(r"(?:^|\n)\s*ANSWER\s*:\s*(.+)", pred, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    first = pred.strip().splitlines()[0].strip() if pred.strip() else ""
    return re.sub(r"^answer\s*:\s*", "", first, flags=re.IGNORECASE).strip()


def is_correct(task: str, row: Dict[str, object]) -> bool:
    pred = normalize_answer(extract_answer_text(str(row.get("prediction", ""))))
    if task == "kvpairs":
        gold = normalize_answer(str(row.get("gold_value", "")))
    else:
        gold = normalize_answer(str(row.get("answer", "")))
    return pred == gold and bool(gold)


def load_model_and_tokenizer(model_alias: str):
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

    force_gpu = os.environ.get("FORCE_GPU", "0") == "1"
    device_map = "auto"
    if force_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("FORCE_GPU=1 but CUDA is not available")
        device_map = {"": 0}
        print("FORCE_GPU=1 -> using cuda:0 for causal mediation")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        torch_dtype=DTYPE,
        device_map=device_map,
    )
    model.eval()
    return model, tokenizer


def decode_prediction(text: str) -> str:
    first = text.strip().splitlines()[0].strip() if text.strip() else ""
    return re.sub(r"^answer\s*:\s*", "", first, flags=re.IGNORECASE).strip()


def collect_pairs(rows: List[Dict[str, object]], task: str, max_pairs: int) -> List[Tuple[Dict[str, object], Dict[str, object]]]:
    by_pos_correct: Dict[int, List[Dict[str, object]]] = {}
    by_pos_wrong: Dict[int, List[Dict[str, object]]] = {}

    for r in rows:
        pos = as_int(r["position"], "position")
        if is_correct(task, r):
            by_pos_correct.setdefault(pos, []).append(r)
        else:
            by_pos_wrong.setdefault(pos, []).append(r)

    pairs: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    for pos in sorted(set(by_pos_correct.keys()) & set(by_pos_wrong.keys())):
        c = by_pos_correct[pos]
        w = by_pos_wrong[pos]
        k = min(len(c), len(w))
        random.shuffle(c)
        random.shuffle(w)
        pairs.extend(list(zip(c[:k], w[:k])))

    random.shuffle(pairs)
    return pairs[:max_pairs]


def summarize_pair_availability(rows: List[Dict[str, object]], task: str) -> Dict[str, object]:
    per_position: Dict[int, Dict[str, int]] = {}
    total_correct = 0
    total_wrong = 0

    for r in rows:
        pos = as_int(r["position"], "position")
        if pos not in per_position:
            per_position[pos] = {"correct": 0, "wrong": 0}

        if is_correct(task, r):
            per_position[pos]["correct"] += 1
            total_correct += 1
        else:
            per_position[pos]["wrong"] += 1
            total_wrong += 1

    serializable = {str(k): v for k, v in sorted(per_position.items())}
    return {
        "total_correct": total_correct,
        "total_wrong": total_wrong,
        "per_position": serializable,
    }


def generate_with_optional_patch(
    model,
    tokenizer,
    prompt: str,
    layer_idx: int,
    patch_vec: torch.Tensor | None,
    max_input_tokens: int | None,
    max_new_tokens: int,
) -> str:
    handle = None
    hook_fire_count = 0
    if patch_vec is not None:
        prompt_len_holder = {"value": None}

        def _patch_hook(module, inputs, output):
            nonlocal hook_fire_count
            if isinstance(output, tuple):
                hidden = output[0].clone()
                # Apply patch once on the prompt forward pass only.
                if prompt_len_holder["value"] is not None and hidden.shape[1] == prompt_len_holder["value"]:
                    hidden[:, -1, :] = patch_vec.to(hidden.device, dtype=hidden.dtype)
                    hook_fire_count += 1
                return (hidden, *output[1:])
            hidden = output.clone()
            if prompt_len_holder["value"] is not None and hidden.shape[1] == prompt_len_holder["value"]:
                hidden[:, -1, :] = patch_vec.to(hidden.device, dtype=hidden.dtype)
                hook_fire_count += 1
            return hidden

        handle = model.model.layers[layer_idx].register_forward_hook(_patch_hook)

    try:
        tokenize_kwargs = {
            "return_tensors": "pt",
            "padding": True,
            "truncation": max_input_tokens is not None,
        }
        if max_input_tokens is not None:
            tokenize_kwargs["max_length"] = max_input_tokens
        enc = tokenizer([prompt], **tokenize_kwargs)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        if patch_vec is not None:
            prompt_len_holder["value"] = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        plen = enc["input_ids"].shape[1]
        out_text = tokenizer.decode(gen[0, plen:], skip_special_tokens=True)
        if patch_vec is not None and hook_fire_count == 0:
            raise RuntimeError(f"Patch hook did not fire at layer index {layer_idx}")
        return decode_prediction(out_text)
    finally:
        if handle is not None:
            handle.remove()


def cached_last_token_vec(model, tokenizer, prompt: str, layer_1based: int, max_input_tokens: int | None) -> torch.Tensor:
    tokenize_kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": max_input_tokens is not None,
    }
    if max_input_tokens is not None:
        tokenize_kwargs["max_length"] = max_input_tokens
    enc = tokenizer([prompt], **tokenize_kwargs)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.inference_mode():
        out = model(**enc, output_hidden_states=True, use_cache=False)
    # hidden_states includes embeddings at index 0.
    h_layer = out.hidden_states[layer_1based]
    idx = (enc["attention_mask"].sum(dim=1) - 1).view(-1, 1, 1).expand(-1, 1, h_layer.shape[-1])
    return torch.gather(h_layer, 1, idx).squeeze(1).detach()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    rows = list(iter_jsonl(args.generation_jsonl))
    pairs = collect_pairs(rows, args.task, args.max_pairs)
    if not pairs:
        availability = summarize_pair_availability(rows, args.task)
        output = {
            "task": args.task,
            "model": args.model,
            "num_pairs": 0,
            "status": "insufficient_pairs",
            "message": "No correct/wrong pairs available for causal mediation. Provide a generation file containing both correct and incorrect cases for the same positions.",
            "pair_availability": availability,
            "layer_flip_rate": {},
            "best_layer": None,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)
        print(output["message"])
        print(f"Saved diagnostic output: {args.output_json}")
        return

    model, tokenizer = load_model_and_tokenizer(args.model)

    num_layers = NUM_LAYERS[args.model]
    layer_flip_rate: Dict[str, float] = {}

    for layer_1based in range(1, num_layers + 1):
        layer_idx = layer_1based - 1
        flips = 0
        total = 0

        for c_row, w_row in pairs:
            gold = str(c_row.get("gold_value", "")) if args.task == "kvpairs" else str(c_row.get("answer", ""))
            gold_norm = normalize_answer(gold)

            patch_vec = cached_last_token_vec(
                model,
                tokenizer,
                str(c_row["prompt"]),
                layer_1based,
                args.max_input_tokens,
            )
            pred = generate_with_optional_patch(
                model=model,
                tokenizer=tokenizer,
                prompt=str(w_row["prompt"]),
                layer_idx=layer_idx,
                patch_vec=patch_vec,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_new_tokens,
            )

            total += 1
            if normalize_answer(pred) == gold_norm and gold_norm:
                flips += 1

        layer_flip_rate[str(layer_1based)] = float(flips / max(1, total))
        print(f"Layer {layer_1based}: flip_rate={layer_flip_rate[str(layer_1based)]:.4f}")

    output = {
        "task": args.task,
        "model": args.model,
        "num_pairs": len(pairs),
        "layer_flip_rate": layer_flip_rate,
        "best_layer": int(max(layer_flip_rate, key=lambda k: layer_flip_rate[k])),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"Saved causal mediation output: {args.output_json}")


if __name__ == "__main__":
    main()
