import json

f = open(
    r'.\results\baseline_kvpairs_llama_lefttrunc.jsonl',
    encoding='utf8'
)

for i, line in enumerate(f):
    if i >= 5:
        break

    print("\n=================")
    print("Record", i)
    print("=================")

    obj = json.loads(line)

    for k, v in obj.items():
        print(k, ":", v)