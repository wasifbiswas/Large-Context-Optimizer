Set-Location "d:\MCA_MAJOR\long_context_iti"
$ErrorActionPreference = 'Stop'
$env:FORCE_GPU = '1'
$env:CUDA_VISIBLE_DEVICES = '0'

function Run-Step {
    param([string]$Cmd)
    Write-Output "RUN $Cmd"
    Invoke-Expression $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed with exit code $LASTEXITCODE"
    }
}

$maxPrompts = 300
$maxInputTokens = 384

Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 probing\train_probes.py --task kvpairs --model mistral --positions 1 10 20 30 40 50 60 70 80 90 100 --max-prompts-per-position $maxPrompts --runs 5 --seed 42 --backend torch --torch-solver adamw --torch-epochs 120 --torch-lr 0.005"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 probing\evaluate_probes.py --task kvpairs --model mistral --positions 1 10 20 30 40 50 60 70 80 90 100 --max-prompts-per-position $maxPrompts --seed 42"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 data\generate_kvpairs.py --num-pairs 100 --positions 1 10 20 30 40 50 60 70 80 90 100 --prompts-per-position 200 --output data\datasets\kvpairs_verify_full.jsonl --seed 42"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 iti\run_baseline_generation.py --task kvpairs --model mistral --input-jsonl data\datasets\kvpairs_verify_full.jsonl --output-jsonl results\baseline_kvpairs_verify_full.jsonl --batch-size 1 --max-input-tokens $maxInputTokens --max-new-tokens 64 --seed 42"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 causal\causal_mediation.py --task kvpairs --model mistral --generation-jsonl results\baseline_kvpairs_verify_full.jsonl --max-pairs 200 --max-input-tokens $maxInputTokens --max-new-tokens 64 --output-json results\causal_kvpairs_verify_full_fix.json --seed 42"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 iti\run_iti_generation.py --task kvpairs --model mistral --mode iti --input-jsonl data\datasets\kvpairs_verify_full.jsonl --output-jsonl results\iti_kvpairs_verify_a01_fix.jsonl --max-input-tokens $maxInputTokens --alpha 0.1 --batch-size 1 --max-new-tokens 64 --seed 42"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 iti\run_iti_generation.py --task kvpairs --model mistral --mode iti --input-jsonl data\datasets\kvpairs_verify_full.jsonl --output-jsonl results\iti_kvpairs_verify_a20_fix.jsonl --max-input-tokens $maxInputTokens --alpha 2.0 --batch-size 1 --max-new-tokens 64 --seed 42"
Run-Step "powershell -ExecutionPolicy Bypass -File .\run_in_conda.ps1 evaluation\compute_accuracy.py --task kvpairs --baseline-jsonl results\baseline_kvpairs_verify_full.jsonl --iti-jsonl results\iti_kvpairs_verify_a20_fix.jsonl --output-json results\accuracy_kvpairs_verify_final_fix.json"
