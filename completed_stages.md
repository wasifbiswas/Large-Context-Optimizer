# Completed Stages

Audit date: 2026-06-11

## Llama3 / Llama 3 Adapter

Completed:

- KVPairs embeddings exist for all default positions: 1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100.
- KVPairs probe training exists for all 32 layers.
- KVPairs probe training summary exists: `long_context_iti/probing/probes/llama3_kvpairs_probe_training_summary.json`.
- KVPairs probe evaluation now exists: `long_context_iti/probing/probes/llama3_kvpairs_probe_eval.json`.
- KVPairs ITI smoke output exists: `long_context_iti/results/iti_kvpairs_llama3_smoke.jsonl`.
- KVPairs smoke accuracy exists: `long_context_iti/results/accuracy_kvpairs_llama3_smoke.json`.
- Llama3 KVPairs figure outputs now exist in `long_context_iti/results/figures_llama`.

Incomplete or blocked:

- Llama3 MDQA embeddings are missing.
- Llama3 MDQA probes are missing.
- Llama3 MDQA probe evaluation is missing.
- Llama3 MDQA baseline, ITI, rerank, and accuracy outputs are missing.
- Llama3 ablation outputs are missing.
- Llama3 causal output is missing.

Integrity warnings:

- `llama3_kvpairs_pos90.meta.json` says `num_prompts=10`, but all 32 layer memmaps are sized as 200 rows. This should be resolved before trusting probe/evaluation outputs that include pos90.
- `results/baseline_kvpairs_smoke.jsonl` has filename `baseline` but row metadata `mode=iti`.
- `results/baseline_kvpairs_llama3.jsonl` has filename `llama3` but row metadata `model=llama`.

Generated figures/results now available:

- `long_context_iti/results/figures_llama/accuracy_vs_position.png`
- `long_context_iti/results/figures_llama/probing_accuracy_per_layer.png`
- `long_context_iti/results/figures_llama/u_curve_comparison.png`
- `long_context_iti/results/figures_llama/probing_accuracy_heatmap.png`
- `long_context_iti/results/figures_llama/probe_vs_generation_layers.png`
- `long_context_iti/results/figures_llama/ucurve_kvpairs_llama3.pdf`
- `long_context_iti/results/figures_llama/llama3_kvpairs_results_summary.json`
- `long_context_iti/results/figures_llama/blocked_required_figures.json`

Required figures blocked:

- `f1_score_vs_position.png`: blocked by missing Llama3 MDQA accuracy JSON with F1.
- `alpha_delta_heatmap.png`: blocked by empty `results/ablation` for Llama3.
- `causal_effect_per_layer.png`: blocked by missing Llama3 causal JSON.

## Mistral

Completed:

- KVPairs embeddings exist for all default KVPairs positions, 10 prompts per position.
- MDQA embeddings exist for positions 1 and 3, 4 prompts per position.
- KVPairs probes, training summary, and probe eval exist.
- MDQA probes, training summary, and probe eval exist.
- Some KVPairs baseline, ITI, and accuracy outputs exist.
- Generic figure pack exists under `long_context_iti/results/figures`.

Incomplete or limited:

- Current Mistral generation outputs are small/partial, not full default-position coverage for all files.
- `results/ablation` is empty.
- No current causal JSON was found under `results`.

## Exact Next Work

1. Done: probe evaluation now accepts `llama3` when run through the adapter launcher.

2. Done: Llama3 KVPairs probe evaluation was generated with:

```powershell
cd d:\MCA_MAJOR\Large-Context-Optimizer\long_context_iti
python llama3\launch_evaluate_probes.py -- --task kvpairs --model llama3 --positions 1 10 20 30 40 50 60 70 80 90 100 --seed 42
```

3. Resolve the Llama3 pos90 metadata mismatch before using that position in publication figures.

4. Produce missing Llama3 MDQA, ablation, and causal artifacts.

5. Generate Llama figures only after all required inputs exist:

```powershell
cd d:\MCA_MAJOR\Large-Context-Optimizer\long_context_iti
powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 evaluation\generate_required_figures.py --accuracy-mdqa results\accuracy_mdqa_llama3_verify.json --accuracy-kvpairs results\accuracy_kvpairs_llama3_smoke.json --probe-eval-mdqa probing\probes\llama3_mdqa_probe_eval.json --probe-eval-kvpairs probing\probes\llama3_kvpairs_probe_eval.json --ablation-glob-dir results\ablation --causal-json results\causal_kvpairs_llama3.json --output-dir results\figures_llama
```
