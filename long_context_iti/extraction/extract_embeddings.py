"""Extract per-layer last-token embeddings for long-context prompts.

This script performs inference-only forward passes with 4-bit quantized models and
stores layer-wise representations in numpy memmaps, split by position.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Allow running as a script from extraction/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BATCH_SIZE,
    DATASETS_DIR,
    DTYPE,
    EMBEDDINGS_DIR,
    HIDDEN_SIZE,
    KV_POSITIONS,
    MDQA_POSITIONS,
    MODELS,
    NUM_LAYERS,
    set_global_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract hidden-state embeddings.")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--model", choices=list(MODELS.keys()), required=True)
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="Prompt JSONL input path. Defaults to data/datasets/{task}.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EMBEDDINGS_DIR,
        help="Directory to store memmaps and metadata.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=None,
        help="Optional tokenizer max_length to reduce VRAM usage for very long prompts.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=0,
        help="Reserved for future generation-based extraction. Forward-only by default.",
    )
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="Optional cap per position for smoke tests (e.g., 100).",
    )
    parser.add_argument(
        "--positions",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of positions to process.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def iter_position_records(input_path: Path, position: int, max_prompts: int | None) -> Iterator[Dict[str, object]]:
    count = 0
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["position"]) != position:
                continue
            yield row
            count += 1
            if max_prompts is not None and count >= max_prompts:
                return


def count_position_records(input_path: Path, position: int, max_prompts: int | None) -> int:
    return sum(1 for _ in iter_position_records(input_path, position, max_prompts))


def batched_prompts(records: Iterator[Dict[str, object]], batch_size: int) -> Iterator[List[str]]:
    batch: List[str] = []
    for row in records:
        batch.append(str(row["prompt"]))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def get_storage_dtype() -> Tuple[np.dtype, str]:
    """Return numpy dtype and a descriptor for saved memmap format."""
    # Use raw bf16 bits in uint16 memmap for robust large-file support on Windows.
    return np.dtype(np.uint16), "bfloat16_uint16"


def last_token_layers_to_numpy(last_token_layers: torch.Tensor, storage_format: str) -> np.ndarray:
    """Convert [B, L, H] tensor to a numpy array matching memmap dtype."""
    if storage_format == "bfloat16":
        arr = last_token_layers.to(torch.float32).cpu().numpy().astype("bfloat16")
        return arr

    # Store raw bf16 bits in uint16 for numpy versions without bfloat16 support.
    bf16 = last_token_layers.to(torch.bfloat16).contiguous()
    return bf16.view(torch.uint16).cpu().numpy()


def load_model_and_tokenizer(model_alias: str):
    model_name = MODELS[model_alias]

    if torch.cuda.is_available():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=DTYPE,
            bnb_4bit_use_double_quant=True,
        )
    else:
        quant_config = None

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    force_gpu = os.environ.get("FORCE_GPU", "0") == "1"
    device_map = "auto" if torch.cuda.is_available() else {"": "cpu"}
    if force_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("FORCE_GPU=1 but CUDA is not available")
        device_map = {"": 0}
        print("FORCE_GPU=1 -> using cuda:0 for extraction")
    elif not torch.cuda.is_available():
        print("CUDA not available -> using CPU for extraction")

    # Choose dtype based on device capability.
    dtype_for_load = DTYPE if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        dtype=dtype_for_load,
        device_map=device_map,
    )
    model.eval()

    return model, tokenizer


def extract_last_token_layers(
    model,
    tokenizer,
    prompts: List[str],
    expected_layers: int,
    expected_hidden: int,
    max_input_tokens: int | None,
) -> torch.Tensor:
    """Extract last-token hidden states with recursive OOM fallback.

    Returns tensor shape [B, L, H]. If a multi-item batch OOMs, it is split and
    processed recursively.
    """
    tokenize_kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": max_input_tokens is not None,
    }
    if max_input_tokens is not None:
        tokenize_kwargs["max_length"] = max_input_tokens

    try:
        encoded = tokenizer(prompts, **tokenize_kwargs)
        encoded = {k: v.to(model.device) for k, v in encoded.items()}

        outputs = model(**encoded, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states

        if len(hidden_states) < expected_layers + 1:
            raise RuntimeError(
                f"Expected at least {expected_layers + 1} hidden-state tensors, "
                f"got {len(hidden_states)}"
            )

        # Use attention_mask to select the final real token per sample.
        # This avoids reading padded token states when prompts have variable lengths.
        attention_mask = encoded["attention_mask"]
        last_token_idx = attention_mask.sum(dim=1) - 1

        per_layer_last: List[torch.Tensor] = []
        gather_idx = last_token_idx.view(-1, 1, 1)
        for layer_h in hidden_states[1 : expected_layers + 1]:
            idx = gather_idx.expand(-1, 1, layer_h.shape[-1])
            per_layer_last.append(torch.gather(layer_h, 1, idx).squeeze(1))

        last_token_layers = torch.stack(per_layer_last, dim=1)

        if last_token_layers.shape[-1] != expected_hidden:
            raise RuntimeError(
                f"Hidden size mismatch: expected {expected_hidden}, got {last_token_layers.shape[-1]}"
            )

        return last_token_layers
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise

        mid = len(prompts) // 2
        left = extract_last_token_layers(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts[:mid],
            expected_layers=expected_layers,
            expected_hidden=expected_hidden,
            max_input_tokens=max_input_tokens,
        )
        right = extract_last_token_layers(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts[mid:],
            expected_layers=expected_layers,
            expected_hidden=expected_hidden,
            max_input_tokens=max_input_tokens,
        )
        return torch.cat([left, right], dim=0)


def extract_position(
    model,
    tokenizer,
    input_path: Path,
    output_dir: Path,
    model_alias: str,
    task: str,
    position: int,
    batch_size: int,
    expected_layers: int,
    expected_hidden: int,
    max_prompts: int | None,
    max_input_tokens: int | None,
) -> None:
    n_records = count_position_records(input_path, position, max_prompts)
    if n_records == 0:
        print(f"[skip] position={position}: no records found")
        return

    storage_dtype, storage_format = get_storage_dtype()

    stem = f"{model_alias}_{task}_pos{position}"
    meta_path = output_dir / f"{stem}.meta.json"

    layer_memmaps: List[np.memmap] = []
    layer_paths: List[Path] = []
    for layer_1based in range(1, expected_layers + 1):
        layer_path = output_dir / f"{stem}_layer{layer_1based}.mmap"
        layer_paths.append(layer_path)
        layer_memmaps.append(
            np.memmap(
                layer_path,
                mode="w+",
                dtype=storage_dtype,
                shape=(n_records, expected_hidden),
            )
        )

    row_offset = 0
    records = iter_position_records(input_path, position, max_prompts)
    n_batches = math.ceil(n_records / batch_size)

    progress = tqdm(
        batched_prompts(records, batch_size),
        total=n_batches,
        desc=f"pos={position}",
        leave=False,
    )

    with torch.inference_mode():
        for prompts in progress:
            last_token_layers = extract_last_token_layers(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                expected_layers=expected_layers,
                expected_hidden=expected_hidden,
                max_input_tokens=max_input_tokens,
            )

            batch_np = last_token_layers_to_numpy(last_token_layers, storage_format)
            batch_n = batch_np.shape[0]
            for layer_idx in range(expected_layers):
                layer_memmaps[layer_idx][row_offset : row_offset + batch_n] = batch_np[:, layer_idx, :]
            row_offset += batch_n

            torch.cuda.empty_cache()

    for mm in layer_memmaps:
        mm.flush()

    metadata = {
        "model_alias": model_alias,
        "model_name": MODELS[model_alias],
        "task": task,
        "position": position,
        "num_prompts": n_records,
        "num_layers": expected_layers,
        "hidden_size": expected_hidden,
        "storage_dtype": str(storage_dtype),
        "storage_format": storage_format,
        "activation_dtype": "torch.bfloat16",
        "max_input_tokens": max_input_tokens,
        "storage_layout": "per_layer_mmap",
        "layer_files": [p.name for p in layer_paths],
        "layer_file_template": f"{stem}_layer{{layer_1based}}.mmap",
    }

    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"[done] position={position} -> {stem}_layer{{1..{expected_layers}}}.mmap")


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    input_jsonl = args.input_jsonl or (DATASETS_DIR / f"{args.task}.jsonl")
    if not input_jsonl.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    positions = args.positions
    if positions is None:
        positions = KV_POSITIONS if args.task == "kvpairs" else MDQA_POSITIONS

    expected_layers = NUM_LAYERS[args.model]
    expected_hidden = HIDDEN_SIZE[args.model]

    model, tokenizer = load_model_and_tokenizer(args.model)

    print(f"Model: {MODELS[args.model]}")
    print(f"Task: {args.task}")
    print(f"Positions: {positions}")
    print(f"Input: {input_jsonl}")
    print(f"Output: {args.output_dir}")

    for position in positions:
        extract_position(
            model=model,
            tokenizer=tokenizer,
            input_path=input_jsonl,
            output_dir=args.output_dir,
            model_alias=args.model,
            task=args.task,
            position=position,
            batch_size=args.batch_size,
            expected_layers=expected_layers,
            expected_hidden=expected_hidden,
            max_prompts=args.max_prompts,
            max_input_tokens=args.max_input_tokens,
        )


if __name__ == "__main__":
    main()
