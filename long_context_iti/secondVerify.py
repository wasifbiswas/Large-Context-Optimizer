import json

path = r"long_context_iti\data\datasets\kvpairs_verify_full.jsonl"

with open(path, "r", encoding="utf-8") as f:
    row = json.loads(next(f))

print(row["position"])
print(len(row["prompt"]))
print(row["prompt"][-500:])