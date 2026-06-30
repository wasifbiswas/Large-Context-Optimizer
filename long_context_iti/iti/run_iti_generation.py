"""Generation with ITI intervention or probe-based reranking baseline."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DTYPE, MODELS, set_global_seed
from config import EMBEDDINGS_DIR, KV_POSITIONS, MDQA_POSITIONS, NUM_LAYERS
from iti.iti_hook import ITIStats, ProbeArtifacts, ProbeConditionedITIHook


DOC_PATTERN = re.compile(r"\[Document\s+(\d+)\]\s*\n", flags=re.IGNORECASE)
UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ITI or rerank generation.")
    parser.add_argument("--task", choices=["kvpairs", "mdqa"], required=True)
    parser.add_argument("--model", choices=list(MODELS.keys()), required=True)
    parser.add_argument("--mode", choices=["iti", "rerank"], default="iti")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, default=PROJECT_ROOT / "probing" / "probes")
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--probe-eval-json", type=Path, default=None)
    parser.add_argument("--layer", type=int, default=None, help="1-based target layer; defaults to l* from probe eval")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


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
        print("FORCE_GPU=1 -> using cuda:0 for ITI generation")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        torch_dtype=DTYPE,
        device_map=device_map,
    )
    model.eval()
    return model, tokenizer


def resolve_probe_params(args: argparse.Namespace) -> Tuple[int, float]:
    if args.layer is not None and args.delta is not None:
        return args.layer, args.delta

    if not args.probe_eval_json:
        default_eval = args.probe_dir / f"{args.model}_{args.task}_probe_eval.json"
        if not default_eval.exists():
            raise FileNotFoundError(
                "Probe layer/delta not provided and default probe eval json not found: "
                f"{default_eval}"
            )
        args.probe_eval_json = default_eval

    with args.probe_eval_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    layer = args.layer or int(payload["l_star"])
    delta = args.delta if args.delta is not None else float(payload["delta"])
    return layer, delta


def load_probe(probe_dir: Path, model_alias: str, task: str, layer_1based: int) -> ProbeArtifacts:
    path = probe_dir / f"{model_alias}_{task}_layer{layer_1based}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Probe file not found: {path}")
    import pickle

    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return ProbeArtifacts(
        coef=np.asarray(payload["coef"], dtype=np.float32),
        intercept=np.asarray(payload["intercept"], dtype=np.float32),
        classes=np.asarray(payload["classes"], dtype=np.int32),
    )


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


def compute_v_probe_from_embeddings(
    probe: ProbeArtifacts,
    embeddings_dir: Path,
    model_alias: str,
    task: str,
    layer_1based: int,
) -> np.ndarray:
    _ = task
    positions = sorted(int(x) for x in probe.classes.tolist())
    expected_layers = NUM_LAYERS[model_alias]
    layer_idx = layer_1based - 1

    if layer_idx < 0 or layer_idx >= expected_layers:
        raise ValueError(f"Invalid layer_1based={layer_1based} for model={model_alias}")

    sum_correct: np.ndarray | None = None
    sum_wrong: np.ndarray | None = None
    n_correct = 0
    n_wrong = 0

    for pos in positions:
        stem = f"{model_alias}_{task}_pos{pos}"
        meta_path = embeddings_dir / f"{stem}.meta.json"
        mmap_path = embeddings_dir / f"{stem}.mmap"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing embedding metadata for position {pos}: {meta_path}")

        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)

        n = as_int(meta["num_prompts"], "num_prompts")
        num_layers = as_int(meta["num_layers"], "num_layers")
        hidden_size = as_int(meta["hidden_size"], "hidden_size")
        storage_format = str(meta["storage_format"])

        if num_layers != expected_layers:
            raise ValueError(
                f"Layer mismatch for {stem}: expected {expected_layers}, got {num_layers}"
            )

        n_use = n
        storage_layout = str(meta.get("storage_layout", "legacy_3d"))
        if storage_layout == "per_layer_mmap":
            layer_files = meta.get("layer_files", [])
            if not isinstance(layer_files, list) or len(layer_files) != num_layers:
                raise ValueError(f"Invalid per-layer metadata for {stem}")
            layer_path = embeddings_dir / str(layer_files[layer_idx])
            if not layer_path.exists():
                raise FileNotFoundError(f"Missing layer memmap: {layer_path}")
            x = read_layer_memmap(layer_path, n_use, hidden_size, storage_format).astype(np.float32)
        else:
            arr = read_memmap(mmap_path, n_use, num_layers, hidden_size, storage_format)
            x = arr[:, layer_idx, :].astype(np.float32)

        logits = x @ probe.coef.T + probe.intercept
        pred = probe.classes[np.argmax(logits, axis=1)]
        correct_mask = pred == pos
        wrong_mask = ~correct_mask

        if np.any(correct_mask):
            block = x[correct_mask].sum(axis=0)
            sum_correct = block if sum_correct is None else (sum_correct + block)
            n_correct += int(np.sum(correct_mask))
        if np.any(wrong_mask):
            block = x[wrong_mask].sum(axis=0)
            sum_wrong = block if sum_wrong is None else (sum_wrong + block)
            n_wrong += int(np.sum(wrong_mask))

    if n_correct == 0 or n_wrong == 0 or sum_correct is None or sum_wrong is None:
        raise RuntimeError(
            f"Cannot compute v_probe: n_correct={n_correct}, n_wrong={n_wrong}."
        )

    v_probe = (sum_correct / n_correct) - (sum_wrong / n_wrong)
    if np.isnan(v_probe).any():
        raise RuntimeError("v_probe contains NaN")
    v_norm = float(np.linalg.norm(v_probe))
    if v_norm <= 1e-6:
        raise RuntimeError("v_probe is near zero")
    return (v_probe / v_norm).astype(np.float32)


def simple_extract_prediction(task: str, text: str) -> str:
    if task == "kvpairs":
        labeled = re.search(r"(?:answer|output)\s*:\s*([0-9a-fA-F\-]{36})", text, flags=re.IGNORECASE)
        if labeled:
            return labeled.group(1).strip()
        any_uuid = UUID_PATTERN.search(text)
        if any_uuid:
            return any_uuid.group(0).strip()

    first = text.strip().splitlines()[0].strip() if text.strip() else ""
    first = re.sub(r"^Answer\s*:\s*", "", first, flags=re.IGNORECASE)
    return first.strip()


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

        if 10 <= doc_id <= 20 and score > middle_best_score:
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


def split_mdqa_documents(prompt: str) -> Tuple[str, List[Tuple[int, str]], str]:
    """Return prefix, documents (doc_id, body), and suffix(question+answer)."""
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

    # Keep everything before first doc marker.
    prefix = pre[: matches[0].start()]
    return prefix, docs, suf


def build_mdqa_prompt(prefix: str, docs: Sequence[Tuple[int, str]], suffix: str) -> str:
    blocks = [prefix.strip()]
    for doc_id, body in docs:
        blocks.append(f"[Document {doc_id}]\n{body}")
    blocks.append(suffix.strip())
    return "\n\n".join([b for b in blocks if b])


def probe_predict_positions(
    model,
    tokenizer,
    prompts: List[str],
    probe: ProbeArtifacts,
    layer_1based: int,
    max_input_tokens: int | None,
) -> np.ndarray:
    tokenize_kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": max_input_tokens is not None,
    }
    if max_input_tokens is not None:
        tokenize_kwargs["max_length"] = max_input_tokens
    enc = tokenizer(prompts, **tokenize_kwargs)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.inference_mode():
        out = model(**enc, output_hidden_states=True, use_cache=False)
    # hidden_states[0]=embed, so layer index is direct 1-based.
    h_layer = out.hidden_states[layer_1based]
    last_idx = (enc["attention_mask"].sum(dim=1) - 1).view(-1, 1, 1).expand(-1, 1, h_layer.shape[-1])
    h = torch.gather(h_layer, 1, last_idx).squeeze(1).float().cpu().numpy()

    logits = h @ probe.coef.T + probe.intercept
    idx = np.argmax(logits, axis=1)
    return probe.classes[idx]


def rerank_mdqa_prompts(prompts: List[str], predicted_doc_ids: np.ndarray) -> List[str]:
    reranked: List[str] = []
    for prompt, pred_doc in zip(prompts, predicted_doc_ids):
        prefix, docs, suffix = split_mdqa_documents(prompt)
        if not docs:
            reranked.append(prompt)
            continue

        pred_doc = int(pred_doc)
        docs_sorted = sorted(docs, key=lambda d: 0 if d[0] == pred_doc else 1)
        reranked.append(build_mdqa_prompt(prefix, docs_sorted, suffix))
    return reranked


def batched(records: List[Dict[str, object]], n: int) -> Iterable[List[Dict[str, object]]]:
    for i in range(0, len(records), n):
        yield records[i : i + n]


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    records = list(iter_jsonl(args.input_jsonl))
    if not records:
        raise RuntimeError(f"No input records found: {args.input_jsonl}")

    layer_1based, delta = resolve_probe_params(args)
    probe = load_probe(args.probe_dir, args.model, args.task, layer_1based)
    v_probe = compute_v_probe_from_embeddings(
        probe=probe,
        embeddings_dir=args.embeddings_dir,
        model_alias=args.model,
        task=args.task,
        layer_1based=layer_1based,
    )

    model, tokenizer = load_model_and_tokenizer(args.model)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    hook_handle = None
    hook: ProbeConditionedITIHook | None = None
    iti_stats = ITIStats()

    if args.mode == "iti":
        target_layer_idx = layer_1based - 1
        if not hasattr(model, "model") or not hasattr(model.model, "layers"):
            raise RuntimeError("Unsupported model architecture for layer hook registration")
        hook = ProbeConditionedITIHook(
            probe=probe,
            v_probe=v_probe,
            alpha=args.alpha,
            delta=delta,
            device=model.device,
        )
        hook_handle = model.model.layers[target_layer_idx].register_forward_hook(hook)

    with args.output_jsonl.open("w", encoding="utf-8") as out:
        with torch.inference_mode():
            for batch in batched(records, max(1, args.batch_size)):
                prompts = [str(r["prompt"]) for r in batch]

                pred_positions = probe_predict_positions(
                    model,
                    tokenizer,
                    prompts,
                    probe,
                    layer_1based,
                    args.max_input_tokens,
                )
                gen_prompts = prompts
                if args.mode == "rerank" and args.task == "mdqa":
                    gen_prompts = rerank_mdqa_prompts(prompts, pred_positions)

                tokenize_kwargs = {
                    "return_tensors": "pt",
                    "padding": True,
                    "truncation": args.max_input_tokens is not None,
                }
                if args.max_input_tokens is not None:
                    tokenize_kwargs["max_length"] = args.max_input_tokens
                enc = tokenizer(gen_prompts, **tokenize_kwargs)
                enc = {k: v.to(model.device) for k, v in enc.items()}

                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=max(args.temperature, 1e-5),
                    pad_token_id=tokenizer.pad_token_id,
                )

                prompt_len = enc["input_ids"].shape[1]
                decoded = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)

                for rec, continuation, pred_pos in zip(batch, decoded, pred_positions):
                    answer_only = simple_extract_prediction(args.task, continuation)
                    source_index, middle_scan_best_doc_id, middle_scan_performed = infer_source_index(
                        args.task,
                        str(rec.get("prompt", "")),
                        answer_only,
                    )
                    row = {
                        "task": rec.get("task", args.task),
                        "position": rec.get("position"),
                        "prompt": rec.get("prompt"),
                        "gold_value": rec.get("gold_value"),
                        "answer": rec.get("answer"),
                        "gold_doc_id": rec.get("gold_doc_id"),
                        "generated_text": continuation,
                        "prediction": build_structured_prediction(source_index, answer_only),
                        "answer_only": answer_only,
                        "source_index": source_index,
                        "middle_scan_performed": middle_scan_performed,
                        "middle_scan_best_doc_id": middle_scan_best_doc_id,
                        "probe_pred_position": int(pred_pos),
                        "mode": args.mode,
                        "model": args.model,
                        "layer": layer_1based,
                        "alpha": args.alpha,
                        "delta": delta,
                    }
                    out.write(json.dumps(row) + "\n")

    if hook_handle is not None and hook is not None:
        hook_handle.remove()
        iti_stats = hook.stats

    print(f"Saved {args.mode} generations to: {args.output_jsonl}")
    if args.mode == "iti":
        print(f"ITI hook seen={iti_stats.num_seen}, triggered={iti_stats.num_triggered}")


if __name__ == "__main__":
    main()
