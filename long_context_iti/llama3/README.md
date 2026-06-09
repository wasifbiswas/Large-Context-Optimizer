# Llama 3.1 ITI adapter (isolated)

This folder contains an isolated adapter to run the repository's ITI pipeline with
Llama 3.1 without changing the original code. It provides:

- `config.py` — a shadow config that the original scripts will import when the
  launchers are used.
- launchers — small wrappers that prepend this folder to `sys.path` and then
  execute the original scripts (`extraction.extract_embeddings`,
  `probing.train_probes`, `iti.run_iti_generation`).

All launchers are non-destructive and do not modify existing project files.

---

## Quickstart: full command list

Follow these steps to reproduce the ITI experiment for Llama 3.1 using this
isolated adapter. Commands assume you're running from the repository root
(`D:/MCA_MAJOR/Large-Context-Optimizer`). Adjust Python/conda env names as needed.

1. Create environment and install dependencies

```bash
conda create -n lci_llama3 python=3.10 -y
conda activate lci_llama3
pip install -r long_context_iti/llama3/requirements_llama3.txt
```

2. Edit the adapter `config.py`

Open `long_context_iti/llama3/config.py` and set `MODELS['llama3']` to your
Llama 3.1 HF repo-id or to a local checkpoint path. Example:

```py
MODELS = {"llama3": "meta-llama/Llama-3-1b"}
```

If you're using a HF-hosted model that requires authentication, export your
token in the environment first (PowerShell or CMD examples shown):

PowerShell:

```powershell
$env:HUGGINGFACE_HUB_TOKEN = "hf_xxx"
```

CMD:

```cmd
set HUGGINGFACE_HUB_TOKEN=hf_xxx
```

3. Small smoke extraction (fast, low-cost)

This runs embedding extraction on a small smoke file to verify model/tokenizer
loading and CUDA availability.

```bash
python long_context_iti/llama3/launch_extract_embeddings.py -- \
  --task kvpairs \
  --model llama3 \
  --input-jsonl long_context_iti/data/datasets/kvpairs_smoke.jsonl \
  --positions 1 10 \
  --batch-size 1 \
  --max-input-tokens 512
```

4. Train probes (use extracted embeddings)

Train the linear probes used by the ITI pipeline. Example arguments follow the
project's `probing/train_probes.py` script interface; adjust `--probe-dir` as
desired.

```bash
python long_context_iti/llama3/launch_train_probes.py -- \
  --model llama3 \
  --task kvpairs \
  --embeddings-dir long_context_iti/extraction/embeddings \
  --probe-dir long_context_iti/probing/probes
```

5. Run ITI generation (single small smoke job)

This runs the original ITI generation script but with the Llama 3.1 `config`
visible via the adapter. Use small `--max-new-tokens` and `--batch-size` for
smoke runs.

```bash
python long_context_iti/llama3/launch_iti.py -- \
  --task mdqa \
  --model llama3 \
  --mode iti \
  --input-jsonl long_context_iti/data/datasets/mdqa_smoke.jsonl \
  --output-jsonl results/iti_mdqa_llama3_smoke.jsonl \
  --alpha 1.0 --delta 0.5 --layer 1 \
  --max-new-tokens 8 --max-input-tokens 1024 --batch-size 1
```

6. Compute accuracy (use original evaluation script)

The compute step reads baseline and ITI JSONL outputs and writes an accuracy
summary JSON used by the plotting scripts.

```bash
python long_context_iti/evaluation/compute_accuracy.py \
  --task mdqa \
  --baseline-jsonl results/baseline_mdqa_smoke.jsonl \
  --iti-jsonl results/iti_mdqa_llama3_smoke.jsonl \
  --output-json results/accuracy_mdqa_llama3_smoke.json
```

7. Generate figures (same scripts as original pipeline)

Once you have the accuracy JSONs and probe-eval JSON, generate the required
PNG figures exactly as the original pipeline does:

```bash
python long_context_iti/evaluation/generate_required_figures.py \
  --accuracy-mdqa results/accuracy_mdqa_llama3_smoke.json \
  --accuracy-kvpairs results/accuracy_kvpairs_smoke.json \
  --probe-eval-mdqa results/probe_eval_mdqa_smoke.json \
  --probe-eval-kvpairs results/probe_eval_kvpairs_smoke.json \
  --ablation-glob-dir results/ablation \
  --causal-json results/causal_kvpairs_smoke.json \
  --output-dir results/figures
```

8. Full pipeline convenience example

This single command runs extraction -> probe training -> ITI (each stage uses
the llama3 adapter). Warning: this can be long and compute-intensive.

```bash
python long_context_iti/llama3/launch_full_pipeline.py -- \
  --extract "--task kvpairs --model llama3 --input-jsonl long_context_iti/data/datasets/kvpairs_smoke.jsonl --positions 1 10 --batch-size 1 --max-input-tokens 512" \
  --train "--model llama3 --task kvpairs --embeddings-dir long_context_iti/extraction/embeddings --probe-dir long_context_iti/probing/probes" \
  --iti "--task kvpairs --model llama3 --mode iti --input-jsonl long_context_iti/data/datasets/kvpairs_smoke.jsonl --output-jsonl results/iti_kvpairs_llama3_full.jsonl --alpha 2.0 --delta 0.5 --layer 16 --max-new-tokens 64 --batch-size 1"
```

## Tips & notes

- Use `--batch-size 1` and small `--max-new-tokens` for smoke tests. Full
  experiments require significant GPU VRAM and runtime.
- The adapter does not modify existing project files — it only provides a
  shadow `config` and launchers that run the original scripts under that
  configuration.
- If you run into HF permission errors, ensure `HUGGINGFACE_HUB_TOKEN` is set
  or the model path points to a local checkpoint.
- For best performance on an RTX 4060, install `bitsandbytes` and use the
  default quantization settings in the project (4-bit). If you prefer not to
  use quantization, edit `iti/run_iti_generation.py` model-loading section to
  remove `quantization_config`.

## Common troubleshooting

- If model download fails with HTTP 403, verify your `HUGGINGFACE_HUB_TOKEN` has access to the repo.
- If you run out of GPU memory, reduce `--batch-size` to 1 and/or use fewer positions.
- To disable 4-bit loading edit `iti/run_iti_generation.py` and remove `quantization_config` from `from_pretrained()`.

---

If you'd like, I can also:

- Add a script to automatically set up a Conda environment and test one smoke
  run on your RTX 4060, or
- Run a smoke test now if you provide the HF repo-id or confirm the placeholder
  in `config.py` is correct and that your environment has `HUGGINGFACE_HUB_TOKEN`.

### Automated Windows setup + smoke script

There's a helper PowerShell script you can run from the repo root which will
create a Conda env, install requirements, and optionally run a smoke extraction
to verify the setup:

```powershell
.\long_context_iti\llama3\setup_and_smoke.ps1
```

The script will prompt you for a Hugging Face token (optional) and remind you
to set `MODELS['llama3']` in `long_context_iti/llama3/config.py` to your model
id or local checkpoint path before running the smoke extraction.
