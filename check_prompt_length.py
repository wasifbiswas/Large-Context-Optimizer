import json

dataset_path = r"long_context_iti\data\datasets\kvpairs_verify_full.jsonl"

with open(dataset_path, "r", encoding="utf-8") as f:
    row = json.loads(next(f))

print("=" * 60)
print("Characters:", len(row["prompt"]))
print("Lines:", len(row["prompt"].splitlines()))
print("=" * 60)