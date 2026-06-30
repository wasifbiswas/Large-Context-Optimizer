from transformers import AutoTokenizer
import json

tok = AutoTokenizer.from_pretrained(
    "meta-llama/Meta-Llama-3-8B-Instruct",
    local_files_only=True
)

with open(
    r"long_context_iti\data\datasets\kvpairs_verify_full.jsonl",
    "r",
    encoding="utf-8"
) as f:
    row = json.loads(next(f))

tokens = tok(row["prompt"]).input_ids

print("Token count =", len(tokens))