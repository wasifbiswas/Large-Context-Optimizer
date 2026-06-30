import json
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Meta-Llama-3-8B-Instruct"
)

with open(
    r"./data/datasets/kvpairs_verify_full.jsonl",
    encoding="utf8"
) as f:
    row = json.loads(next(f))

prompt = row["prompt"]

tokens = tokenizer(prompt)["input_ids"]

print("TOKEN COUNT =", len(tokens))