# Repository Audit

Audit date: 2026-06-11

## Scope Read

I inspected the active ITI project under `long_context_iti`, including Python modules, PowerShell and shell launchers, README/config files, JSON/JSONL result artifacts, notebook structure, generated figures, embedding metadata, probe summaries, and the separate `retrieval_comparison_demo`. Binary artifacts such as `.mmap`, `.pkl`, `.png`, and `.pdf` were audited by metadata, size, naming, counts, and dependent JSON metadata rather than dumped as raw bytes.

The working tree already had user changes before this audit:

- `long_context_iti/extraction/extract_embeddings.py`
- `long_context_iti/llama3/config.py`
- `long_context_iti/probing/train_probes.py`
- untracked `.claude/`
- untracked `long_context_iti/evaluation/evaluate_embeddings.py`

## Current Architecture

Primary project: `long_context_iti`

- `config.py`: shared root paths, model aliases, layer counts, hidden sizes, default positions, alpha/delta grids, seed helper.
- `data/`: synthetic dataset generation for KVPairs and MDQA.
- `extraction/`: transformer hidden-state extraction into per-layer memmaps plus metadata.
- `probing/`: per-layer logistic/torch probes and probe evaluation.
- `iti/`: baseline generation, ITI generation, rerank mode, and forward-hook implementation.
- `evaluation/`: accuracy, U-curve plotting, ablation heatmap, required figure generation, and an untracked embedding-stat utility.
- `causal/`: activation-patching causal mediation.
- `llama3/`: isolated adapter that shadows `config.py` to add a `llama3` model alias without modifying most original scripts.
- `results/`: generation outputs, accuracy JSON, figures, and logs.
- `Mannual Result/`: env-driven wrapper that calls `run_all_results.ps1` and exports figure image files.

Secondary project: `retrieval_comparison_demo`

- Standalone beginner GPT-2 retrieval comparison demo.
- Uses dummy examples, prompt engineering, word-overlap context filtering, `results.json`, and `performance_comparison.png`.
- No dependency path into the ITI pipeline.

## Pipeline Reconstruction

Stage 1: dataset generation

- KVPairs: `data/generate_kvpairs.py`
- MDQA: `data/generate_mdqa.py`
- Outputs JSONL records with prompt, task, position, and task-specific gold fields.
- Main datasets currently present:
  - `data/datasets/kvpairs_smoke.jsonl`
  - `data/datasets/kvpairs_conda_smoke.jsonl`
  - `data/datasets/kvpairs_smoke_small.jsonl`
  - `data/datasets/kvpairs_verify.jsonl`
  - `data/datasets/kvpairs_verify_full.jsonl`
  - `data/datasets/mdqa_smoke.jsonl`
  - `data/datasets/mdqa_verify.jsonl`

Stage 2: embedding extraction

- Script: `extraction/extract_embeddings.py`
- Loads HF causal LM, uses 4-bit quantization on CUDA, extracts last real token hidden states for each transformer layer.
- Current layout is per-layer memmaps:
  - `{model}_{task}_pos{position}.meta.json`
  - `{model}_{task}_pos{position}_layer{1..32}.mmap`
- Metadata records model alias, task, position, prompt count, hidden size, storage format, and layer files.

Stage 3: probe training

- Script: `probing/train_probes.py`
- Trains one classifier per layer across position labels.
- Supports `mistral`, `llama`, and `llama3`.
- Writes:
  - `{model}_{task}_layer{layer}.pkl`
  - `{model}_{task}_probe_training_summary.json`
  - optional live probe-vs-generation plot.

Stage 4: probe evaluation

- Script: `probing/evaluate_probes.py`
- Computes layer/position accuracy, layer mean accuracy, `l_star`, and `delta`.
- Compatibility update applied: the script now derives model choices from `NUM_LAYERS`, and `llama3/launch_evaluate_probes.py` runs it under the adapter config.

Stage 5: ITI generation and rerank

- Baseline: `iti/run_baseline_generation.py`
- ITI/rerank: `iti/run_iti_generation.py`
- ITI loads probe eval JSON unless `--layer` and `--delta` are supplied.
- `iti/iti_hook.py` applies `h_last += alpha * v_probe` when probe confidence exceeds `delta`.

Stage 6: evaluation

- Script: `evaluation/compute_accuracy.py`
- Computes exact match by position for KVPairs and exact match/F1 for MDQA.
- Strictly validates expected positions unless `--allow-missing-positions` is passed.

Stage 7: ablation study

- Orchestrated by `run_all_results.ps1`.
- Runs MDQA ITI across alpha/delta grids.
- Writes `results/ablation/acc_mdqa_a*_d*.json` with alpha/delta metadata.
- `evaluation/ablation.py` plots an EM-improvement heatmap.
- Current `results/ablation` directory exists but is empty.

Stage 8: causal analysis

- Script: `causal/causal_mediation.py`
- Needs a generation JSONL containing both correct and wrong rows for the same positions.
- Writes `layer_flip_rate` and `best_layer`.
- No current Llama/Llama3 causal JSON was found.

Stage 9: figure generation

- `evaluation/plot_ucurve.py`: U-curve PDF from one accuracy JSON and optional probe eval.
- `evaluation/generate_required_figures.py`: generates six required PNGs at 300 DPI, but requires MDQA accuracy, KVPairs accuracy, MDQA probe eval, KVPairs probe eval, ablation JSONs, and causal JSON.
- Current generic figures exist under `results/figures`, but no Llama-specific files exist under `results/figures_llama`.

## Model Artifact Inventory

### Llama3 / Llama 3 adapter

Model alias discovered: `llama3`

Configured HF model: `meta-llama/Meta-Llama-3-8B-Instruct`

Embeddings:

- Location: `long_context_iti/extraction/embeddings`
- Task: KVPairs only.
- Positions present: 1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100.
- Layers: 32 per position.
- Hidden size: 4096.
- Stage: embedding extraction.
- Dependent stages: probe training, probe evaluation, ITI v_probe computation.
- Sizes by metadata:
  - pos1: 4 prompts, about 1.00 MiB
  - pos10: 4 prompts, about 1.00 MiB
  - pos20: 200 prompts, about 50.0 MiB
  - pos30: 200 prompts, about 50.0 MiB
  - pos40: 200 prompts, about 50.0 MiB
  - pos50: 200 prompts, about 50.0 MiB
  - pos60: 200 prompts, about 50.0 MiB
  - pos70: 200 prompts, about 50.0 MiB
  - pos80: 200 prompts, about 50.0 MiB
  - pos90: metadata says 10 prompts, but layer files are 1,638,400 bytes each, matching 200 prompts. This is an integrity mismatch across all 32 layers.
  - pos100: 10 prompts, about 2.50 MiB

Probe files:

- Location: `long_context_iti/probing/probes`
- 32 files: `llama3_kvpairs_layer1.pkl` through `llama3_kvpairs_layer32.pkl`
- Each probe file is about 197 KB.
- Training summary: `llama3_kvpairs_probe_training_summary.json` (53,609 bytes)
- Live plot: `llama3_kvpairs_probe_vs_generation_layers.png` (104,093 bytes)
- Stage: probe training.
- Dependent stages: probe evaluation, ITI generation.

Probe evaluation:

- Present: `probing/probes/llama3_kvpairs_probe_eval.json`
- Result summary: `l_star=32`, `l_star_overall_accuracy=0.34265734265734266`, `delta=0.2279760092496872`.

Generation/evaluation outputs:

- `results/iti_kvpairs_llama3_smoke.jsonl`: 110 rows, positions 1,10,20,30,40,50,60,70,80,90,100, model field `llama3`, mode `iti`.
- `results/accuracy_kvpairs_llama3_smoke.json`: KVPairs accuracy, 110 baseline rows and 110 ITI rows, both overall EM 0.0.
- `results/baseline_kvpairs_llama3.jsonl`: 8 rows, positions 1 and 10, model field `llama`, mode `baseline`. Filename says llama3, row metadata says llama.
- `results/baseline_kvpairs_smoke.jsonl`: 110 rows, positions 1,10,20,30,40,50,60,70,80,90,100, model field `llama3`, but mode field is `iti` despite baseline filename.
- `results/accuracy_kvpairs_llama_smoke_small.json`: minimal old metric JSON, not in current `compute_accuracy.py` schema.

ITI outputs:

- Present for KVPairs smoke as above.
- No Llama3 MDQA ITI output found.

Rerank outputs:

- No Llama3 rerank output found.

Ablation outputs:

- No Llama3 ablation outputs found.

Causal outputs:

- No Llama3 causal JSON found.

Figures:

- Llama3 KVPairs figures and summaries now exist in `results/figures_llama`:
  - `accuracy_vs_position.png`
  - `probing_accuracy_per_layer.png`
  - `u_curve_comparison.png`
  - `probing_accuracy_heatmap.png`
  - `probe_vs_generation_layers.png`
  - `ucurve_kvpairs_llama3.pdf`
  - `llama3_kvpairs_results_summary.json`
  - `blocked_required_figures.json`
- Generic `results/figures` contains the six requested PNGs and two extras, but timestamps are from 2026-04-04 and they are not Llama-specific by path or naming.

### Llama alias

Model alias discovered: `llama`

Configured HF model: `meta-llama/Meta-Llama-3-8B-Instruct`

Artifacts:

- No `llama_*` embeddings were found.
- No `llama_*` probes were found.
- `results/accuracy_kvpairs_llama_smoke_small.json` exists but is a minimal old schema with baseline/ITI EM 0.0.
- `results/baseline_kvpairs_llama3.jsonl` has row model `llama`, but the filename uses `llama3`.

Current state:

- Insufficient for Llama alias probe/ITI/figure workflow.

### Mistral

Model alias discovered: `mistral`

Configured HF model: `mistralai/Mistral-7B-Instruct-v0.3`

Embeddings:

- Location: `long_context_iti/extraction/embeddings`
- KVPairs positions: 1,10,20,30,40,50,60,70,80,90,100.
- KVPairs prompt count: 10 per position.
- MDQA positions: 1 and 3.
- MDQA prompt count: 4 per position.
- All Mistral metadata/file-size checks passed.

Probe files:

- KVPairs: 32 `mistral_kvpairs_layer*.pkl` files, training summary, probe eval JSON, live plot.
- MDQA: 32 `mistral_mdqa_layer*.pkl` files, training summary, probe eval JSON.
- Additional copy: `results/mistral_probes_max_util/mistral_kvpairs_probe_eval.json`.

Generation/evaluation outputs:

- `results/baseline_kvpairs_verify_full_live.jsonl`: 12 rows, position 1 only.
- `results/baseline_kvpairs_verify_live.jsonl`: 8 rows, positions 1 and 10.
- `results/iti_kvpairs_verify_live_a20.jsonl`: 8 rows, positions 1 and 10.
- `results/accuracy_kvpairs_verify_live_a20.json`: KVPairs baseline and ITI counts 8, both EM 0.0.

Figures:

- Generic `results/figures` has all required figure names:
  - `accuracy_vs_position.png`
  - `probing_accuracy_per_layer.png`
  - `u_curve_comparison.png`
  - `f1_score_vs_position.png`
  - `alpha_delta_heatmap.png`
  - `causal_effect_per_layer.png`
- Also present:
  - `probe_vs_generation_live.png`
  - `ucurve_kvpairs_verify.pdf`
- These were not regenerated during this audit.

## Current Project State

Llama3 KVPairs has partial completion:

- Embeddings exist for all 11 default KVPairs positions, but with uneven prompt counts and a pos90 metadata mismatch.
- Probe training completed for all 32 layers.
- Probe evaluation completed for KVPairs.
- KVPairs smoke ITI and accuracy outputs exist.
- KVPairs Llama3 figures exist under `results/figures_llama`.
- MDQA Llama3 artifacts are missing.
- Llama3 ablation and causal artifacts are missing.
- Llama-specific MDQA/F1, ablation, and causal figures remain blocked by missing inputs.

Mistral has broader artifacts but mostly smoke/small-scale data and generic figures.

The preferred `results/{model}/{stage}` organization is not currently used. I do not recommend automatic migration yet because current scripts hardcode legacy locations (`extraction/embeddings`, `probing/probes`, `results/figures`) and the Llama3 state is incomplete. A safe migration should happen only after adding path aliases or compatibility copy/symlink logic.

## Figure Generation Decision

The complete requested Llama figure pack is still partially blocked, but all KVPairs figures supported by existing artifacts have been generated.

Required by `generate_required_figures.py`:

- MDQA accuracy JSON: missing for Llama3.
- KVPairs accuracy JSON: present as `results/accuracy_kvpairs_llama3_smoke.json`.
- MDQA probe eval JSON: missing for Llama3.
- KVPairs probe eval JSON: present as `probing/probes/llama3_kvpairs_probe_eval.json`.
- Ablation directory with `acc_mdqa_a*_d*.json`: empty.
- Causal JSON with `layer_flip_rate`: missing for Llama3.

Generated now:

- `results/figures_llama/accuracy_vs_position.png`
- `results/figures_llama/probing_accuracy_per_layer.png`
- `results/figures_llama/u_curve_comparison.png`
- `results/figures_llama/probing_accuracy_heatmap.png`
- `results/figures_llama/probe_vs_generation_layers.png`
- `results/figures_llama/ucurve_kvpairs_llama3.pdf`

Not generated because inputs are missing:

- `f1_score_vs_position.png`
- `alpha_delta_heatmap.png`
- `causal_effect_per_layer.png`

## Exact Next Commands

From repository root:

1. Done: fix probe-evaluation compatibility for `llama3`.

   `probing/evaluate_probes.py` now derives choices from `NUM_LAYERS.keys()`, and `llama3/launch_evaluate_probes.py` was added.

2. Done: evaluate existing Llama3 KVPairs probes after that compatibility fix:

```powershell
cd d:\MCA_MAJOR\Large-Context-Optimizer\long_context_iti
python llama3\launch_evaluate_probes.py -- --task kvpairs --model llama3 --positions 1 10 20 30 40 50 60 70 80 90 100 --seed 42
```

3. If the pos90 metadata mismatch is not intentional, regenerate only Llama3 KVPairs pos90 embeddings or repair the metadata to match the actual 200-row layer files after verifying provenance.

Regenerate command:

```powershell
cd d:\MCA_MAJOR\Large-Context-Optimizer\long_context_iti
powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 extraction\extract_embeddings.py --task kvpairs --model llama3 --input-jsonl data\datasets\kvpairs_verify_full.jsonl --positions 90 --max-prompts 200 --batch-size 1 --max-input-tokens 384 --seed 42
```

4. Generate/evaluate Llama3 MDQA embeddings, probes, baseline, ITI, rerank, and accuracy before attempting the six required figures.

Example MDQA probe path after embeddings exist:

```powershell
cd d:\MCA_MAJOR\Large-Context-Optimizer\long_context_iti
powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 extraction\extract_embeddings.py --task mdqa --model llama3 --input-jsonl data\datasets\mdqa_verify.jsonl --positions 1 3 --max-prompts 300 --batch-size 1 --max-input-tokens 384 --seed 42
powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 probing\train_probes.py --task mdqa --model llama3 --positions 1 3 --max-prompts-per-position 300 --runs 5 --seed 42
powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 probing\evaluate_probes.py --task mdqa --model llama3 --positions 1 3 --max-prompts-per-position 300 --seed 42
```

5. Once all required inputs exist, generate the figure pack:

```powershell
cd d:\MCA_MAJOR\Large-Context-Optimizer\long_context_iti
powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 evaluation\generate_required_figures.py --accuracy-mdqa results\accuracy_mdqa_llama3_verify.json --accuracy-kvpairs results\accuracy_kvpairs_llama3_smoke.json --probe-eval-mdqa probing\probes\llama3_mdqa_probe_eval.json --probe-eval-kvpairs probing\probes\llama3_kvpairs_probe_eval.json --ablation-glob-dir results\ablation --causal-json results\causal_kvpairs_llama3.json --output-dir results\figures_llama
```
