<#
Simple Windows setup + smoke runner for Llama3 ITI adapter.

Usage: Run this from the repository root (D:\MCA_MAJOR\Large-Context-Optimizer) in PowerShell.
  .\long_context_iti\llama3\setup_and_smoke.ps1

What it does:
- Creates a Conda env named `lci_llama3` (if missing)
- Installs Python requirements into the env via pip
- Prompts for `HUGGINGFACE_HUB_TOKEN` (optional)
- Prompts for model id (or uses the value already in config.py)
- Runs a small smoke extraction to verify model loading

Note: The script only runs the smoke extraction after setup; it does not
modify project files except to optionally set environment variables for the
current PowerShell session.
#>

param()

function ExitOnError($code, $msg) {
    if ($code -ne 0) {
        Write-Host "ERROR: $msg" -ForegroundColor Red
        exit $code
    }
}

Write-Host "== Llama3 ITI: setup_and_smoke.ps1 ==" -ForegroundColor Cyan

# 1) Ensure conda is available
try {
    conda --version > $null 2>&1
}
catch {
    Write-Host "Conda not found in PATH. Please install Anaconda/Miniconda and ensure 'conda' is available." -ForegroundColor Yellow
    exit 1
}

$envName = "lci_llama3"
Write-Host "Creating conda env '$envName' (if it doesn't exist)" -ForegroundColor Green
conda info --envs | Select-String $envName > $null
if ($LASTEXITCODE -ne 0) {
    conda create -n $envName python=3.10 -y
    ExitOnError $LASTEXITCODE "Failed to create conda environment $envName"
}
else {
    Write-Host "Conda env $envName already exists; skipping create." -ForegroundColor Green
}

Write-Host "Activating conda env $envName" -ForegroundColor Green
& conda activate $envName
if ($LASTEXITCODE -ne 0) {
    Write-Host "Note: conda activate may not work inside non-interactive shells. Please activate manually: conda activate $envName" -ForegroundColor Yellow
}

Write-Host "Installing Python requirements (pip)" -ForegroundColor Green
pip install -r long_context_iti/llama3/requirements_llama3.txt
ExitOnError $LASTEXITCODE "Failed to install requirements"

# Ask for HF token if not present
if (-not $env:HUGGINGFACE_HUB_TOKEN) {
    $token = Read-Host -Prompt "Hugging Face token not found in env. Paste HUGGINGFACE_HUB_TOKEN now (or leave blank to skip)"
    if ($token) {
        $env:HUGGINGFACE_HUB_TOKEN = $token
        Write-Host "HUGGINGFACE_HUB_TOKEN set for this session." -ForegroundColor Green
    }
    else {
        Write-Host "Continuing without token (public model only)." -ForegroundColor Yellow
    }
}
else {
    Write-Host "HUGGINGFACE_HUB_TOKEN already set in environment." -ForegroundColor Green
}

# Ask for model id
$defaultModel = "meta-llama/Llama-3-1b"
$modelInput = Read-Host -Prompt "Enter Llama 3.1 model id or local path (leave blank to use default: $defaultModel)"
if (-not $modelInput) {
    $modelInput = $defaultModel
}

Write-Host "Running a smoke extraction to verify model/tokenizer loading (this may download weights)." -ForegroundColor Cyan

$cmd = "python long_context_iti/llama3/launch_extract_embeddings.py -- --task kvpairs --model llama3 --input-jsonl long_context_iti/data/datasets/kvpairs_smoke.jsonl --positions 1 --batch-size 1 --max-input-tokens 128"
Write-Host "Command: $cmd" -ForegroundColor Gray

Write-Host "NOTE: Ensure you set MODELS['llama3'] in long_context_iti/llama3/config.py to: $modelInput" -ForegroundColor Yellow

Write-Host "Proceed with smoke run? (y/N)" -NoNewline
$confirm = Read-Host
if ($confirm -ne 'y' -and $confirm -ne 'Y') {
    Write-Host "Aborting smoke run. You can run the command manually after editing config.py." -ForegroundColor Yellow
    exit 0
}

Invoke-Expression $cmd
ExitOnError $LASTEXITCODE "Smoke extraction failed"

Write-Host "Smoke extraction completed. Check results/ and logs for output." -ForegroundColor Green
