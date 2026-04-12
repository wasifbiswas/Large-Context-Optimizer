# Probe-Conditioned ITI for Long-Context Failures

This repository is an inference-only pipeline to reproduce and extend the
"Know but Don't Tell" behavior for long-context retrieval.

Current implemented stages:

- Configuration
- KV-pairs data generation
- MDQA data generation
- Embedding extraction (4-bit model loading, per-layer last-token states)
- Probe training (per-layer logistic probes)
- Probe evaluation (layer selection + delta threshold)
- ITI generation and probe-rerank baseline
- Evaluation and plotting
- Causal mediation via activation patching
- Overnight extraction runners with GPU logging

## 1) Requirements

Hardware target used for this project:

- GPU: RTX 4060 (8GB VRAM)
- CPU: Ryzen 7 5700x
- RAM: 16GB
- Disk: 100GB

Software:

- Python 3.10 or 3.11
- NVIDIA driver + CUDA-compatible PyTorch install
- Access to gated models if required by provider policy

Install dependencies:

```powershell
cd long_context_iti
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Conda-first workflow (Windows)

This workspace is configured to run using the Conda env at `d:/MCA_MAJOR/.conda`.

Run any project script through the provided wrapper:

```powershell
powershell -ExecutionPolicy Bypass -File run_in_conda.ps1 data/generate_kvpairs.py --prompts-per-position 100 --output data/datasets/kvpairs_smoke.jsonl
```

For extraction runner, use the Conda-aware PowerShell runner:

```powershell
powershell -ExecutionPolicy Bypass -File extraction/batch_runner.ps1 -Model mistral -CondaPrefix d:/MCA_MAJOR/.conda -MaxInputTokens 512 -BatchSize 1
```

If you plan to run the `llama` alias, authenticate and request gated access first:

```powershell
C:/Users/nemesis/anaconda3/Scripts/conda.exe run -p d:/MCA_MAJOR/.conda --no-capture-output huggingface-cli login
```

## 2) Project Layout

```text
long_context_iti/
  config.py
  requirements.txt
  README.md
  data/
    generate_kvpairs.py
    generate_mdqa.py
    datasets/
  extraction/
    extract_embeddings.py
    batch_runner.sh
    batch_runner.ps1
    embeddings/
  probing/
    train_probes.py
    evaluate_probes.py
    probes/
  iti/
    iti_hook.py
    run_baseline_generation.py
    run_iti_generation.py
  evaluation/
    compute_accuracy.py
    plot_ucurve.py
    ablation.py
  causal/
    causal_mediation.py
  results/
    figures/
```

## 3) Quick Start (Smoke Test: 100 prompts)

This verifies the full currently-implemented pipeline before scaling.

### Step A: Generate KV-pairs prompts

```powershell
python data/generate_kvpairs.py --prompts-per-position 100 --output data/datasets/kvpairs_smoke.jsonl
```

### Step B: Extract embeddings (single position first)

```powershell
python extraction/extract_embeddings.py --task kvpairs --model mistral --input-jsonl data/datasets/kvpairs_smoke.jsonl --positions 1 --max-prompts 100 --batch-size 1 --max-input-tokens 256
```

This writes:

- `extraction/embeddings/mistral_kvpairs_pos1.mmap`
- `extraction/embeddings/mistral_kvpairs_pos1.meta.json`

### Step C: Train probes

```powershell
python probing/train_probes.py --task kvpairs --model mistral --max-prompts-per-position 100
```

This writes one probe file per layer into `probing/probes/` and a summary json.

### Step D: Evaluate probes (find l\* and delta)

```powershell
python probing/evaluate_probes.py --task kvpairs --model mistral --max-prompts-per-position 100
```

This writes evaluation output in `probing/probes/` including:

- per-layer/per-position probe accuracy matrix
- selected `l_star`
- selected `delta` threshold

## 4) Scale Up to Full KV Run

Generate the full dataset (11 positions x 10,000 each):

```powershell
python data/generate_kvpairs.py --prompts-per-position 10000 --output data/datasets/kvpairs.jsonl
```

Run extraction for all default KV positions:

```powershell
python extraction/extract_embeddings.py --task kvpairs --model mistral --input-jsonl data/datasets/kvpairs.jsonl --batch-size 1 --max-input-tokens 512
```

Train and evaluate probes on full extracted embeddings:

```powershell
python probing/train_probes.py --task kvpairs --model mistral
python probing/evaluate_probes.py --task kvpairs --model mistral
```

## 5) Generate MDQA Data

From TriviaQA (default source):

```powershell
python data/generate_mdqa.py --source triviaqa --split train --prompts-per-position 100 --output data/datasets/mdqa_smoke.jsonl
```

From local QA jsonl (fields: question, answer):

```powershell
python data/generate_mdqa.py --source local --qa-jsonl data/datasets/my_qa.jsonl --prompts-per-position 100 --output data/datasets/mdqa_smoke.jsonl
```

Then extract MDQA embeddings with memory-safe settings:

```powershell
python extraction/extract_embeddings.py --task mdqa --model mistral --input-jsonl data/datasets/mdqa_smoke.jsonl --positions 1 3 --max-prompts 20 --batch-size 1 --max-input-tokens 256
```

## 6) Run Baseline vs ITI

Baseline generation:

```powershell
python iti/run_baseline_generation.py --task kvpairs --model mistral --input-jsonl data/datasets/kvpairs_smoke.jsonl --output-jsonl results/baseline_kvpairs.jsonl --batch-size 1 --max-new-tokens 16
```

ITI generation (layer/delta auto-loaded from probe eval):

```powershell
python iti/run_iti_generation.py --task kvpairs --model mistral --mode iti --input-jsonl data/datasets/kvpairs_smoke.jsonl --output-jsonl results/iti_kvpairs.jsonl --alpha 1.0 --batch-size 1 --max-new-tokens 16
```

Probe rerank baseline (primarily for MDQA):

```powershell
python iti/run_iti_generation.py --task mdqa --model mistral --mode rerank --input-jsonl data/datasets/mdqa_smoke.jsonl --output-jsonl results/rerank_mdqa.jsonl --batch-size 1 --max-new-tokens 16
```

## 7) Evaluate and Plot

Compute metrics:

```powershell
python evaluation/compute_accuracy.py --task kvpairs --baseline-jsonl results/baseline_kvpairs.jsonl --iti-jsonl results/iti_kvpairs.jsonl --output-json results/accuracy_kvpairs.json
```

Plot position curves:

```powershell
python evaluation/plot_ucurve.py --accuracy-json results/accuracy_kvpairs.json --probe-eval-json probing/probes/mistral_kvpairs_probe_eval.json --output-pdf results/figures/ucurve_kvpairs.pdf
```

Alpha-delta ablation heatmap (expects a set of accuracy json files with alpha/delta fields):

```powershell
python evaluation/ablation.py --input-glob "results/ablation/*.json" --output-png results/figures/ablation_heatmap.png
```

## 8) Causal Mediation

Run activation patching from generation outputs that include both correct and incorrect cases:

```powershell
python causal/causal_mediation.py --task kvpairs --model mistral --generation-jsonl results/baseline_kvpairs.jsonl --max-pairs 100 --output-json results/causal_kvpairs.json
```

## 9) Overnight Extraction Runner

Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File extraction/batch_runner.ps1 -Model mistral -MaxInputTokens 512 -BatchSize 1
```

Bash (Linux/WSL):

```bash
bash extraction/batch_runner.sh mistral 512 1
```

Runners execute sequentially:

1. kvpairs
2. mdqa

Logs are saved under `extraction/logs/`:

- `*_run.log` for script output
- `*_gpu.log` for periodic `nvidia-smi` snapshots (every 60s)

## 10) Model Choices

Supported aliases (from config):

- `mistral` -> `mistralai/Mistral-7B-Instruct-v0.3`
- `llama` -> `meta-llama/Meta-Llama-3-8B-Instruct`

Switch model in commands with `--model llama` where applicable.

## 11) Reproducibility

The scripts expose `--seed` options (default 42). The shared seed helper sets:

- Python random
- NumPy random
- PyTorch seeds (CPU and CUDA)

## 12) Storage and Memory Notes

- Embeddings are saved as memmaps in `extraction/embeddings/`.
- Probing loads one memmap block per position and works in CPU-friendly format.
- On 8GB VRAM, use `--batch-size 1` and keep `--max-input-tokens` around 256-512.
- For 100GB disk constraints, remove old embedding files once probes are trained.

## 13) Current Scope vs Planned Scope

Implemented now:

- KV data generation
- MDQA data generation
- Embedding extraction
- Probe train/eval
- ITI generation + rerank baseline
- Evaluation + plotting
- Causal mediation
- Extraction runners

Planned next:

- Probe quality calibration and confidence analysis across positions
- Full-scale MDQA retrieval pipeline with gold-document provenance checks
- Experiment orchestration for large ablation sweeps and automated report generation

## 14) Common Commands (Copy/Paste)

```powershell
# 1) Install
python -m pip install -r requirements.txt

# 2) Smoke data
python data/generate_kvpairs.py --prompts-per-position 100 --output data/datasets/kvpairs_smoke.jsonl

# 3) Smoke extraction
python extraction/extract_embeddings.py --task kvpairs --model mistral --input-jsonl data/datasets/kvpairs_smoke.jsonl --positions 1 --max-prompts 100 --batch-size 1 --max-input-tokens 256

# 4) Smoke probes
python probing/train_probes.py --task kvpairs --model mistral --max-prompts-per-position 100
python probing/evaluate_probes.py --task kvpairs --model mistral --max-prompts-per-position 100
```

## 15) One-Command Full Results Run

To generate the full project result artifacts (generation outputs, probe evals,
accuracy JSONs, ablation files, and required figures) from one script:

```powershell
powershell -ExecutionPolicy Bypass -File run_all_results.ps1
```

Useful options:

```powershell
# Print all steps without running model jobs
powershell -ExecutionPolicy Bypass -File run_all_results.ps1 -DryRun

# Resume mode: skip steps whose main output files already exist
powershell -ExecutionPolicy Bypass -File run_all_results.ps1 -SkipExisting

# Regenerate MDQA dataset (default uses the existing data/datasets/mdqa_verify.jsonl)
powershell -ExecutionPolicy Bypass -File run_all_results.ps1 -RegenerateMdqaDataset
```
