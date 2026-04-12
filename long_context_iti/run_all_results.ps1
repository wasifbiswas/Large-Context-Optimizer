param(
    [string]$Model = "mistral",
    [int]$Seed = 42,
    [int]$BatchSize = 1,
    [int]$MaxInputTokens = 384,
    [int]$MaxNewTokens = 64,
    [int]$KVPairsPromptsPerPosition = 200,
    [int]$MdqaPromptsPerPosition = 200,
    [int]$ExtractionMaxPromptsPerPosition = 300,
    [int]$ProbeRuns = 5,
    [double]$MainItiAlphaKvpairs = 2.0,
    [double]$MainItiAlphaMdqa = 1.0,
    [int[]]$KVPairsPositions = @(1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
    [int[]]$MdqaPositions = @(1, 3),
    [double[]]$AblationAlphas = @(0.1, 1.0, 5.0),
    [double[]]$AblationDeltas = @(0.2, 0.5, 0.8),
    [string]$KVPairsDataset = "data/datasets/kvpairs_verify_full.jsonl",
    [string]$MdqaDataset = "data/datasets/mdqa_verify.jsonl",
    [switch]$SkipDataGeneration,
    [switch]$RegenerateMdqaDataset,
    [ValidateSet("triviaqa", "local")]
    [string]$MdqaSource = "triviaqa",
    [string]$MdqaQaJsonl = "",
    [string]$MdqaSplit = "train",
    [int]$MdqaNumDocs = 30,
    [int]$MdqaMaxSourceExamples = 5000,
    [bool]$ForceGpu = $true,
    [switch]$SkipExisting,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$runInConda = Join-Path $projectRoot "run_in_conda.ps1"

if (-not (Test-Path $runInConda)) {
    throw "run_in_conda.ps1 not found at: $runInConda"
}

Set-Location $projectRoot

if ($ForceGpu) {
    $env:FORCE_GPU = "1"
    if (-not $env:CUDA_VISIBLE_DEVICES) {
        $env:CUDA_VISIBLE_DEVICES = "0"
    }
}
else {
    $env:FORCE_GPU = "0"
}

function Resolve-ProjectPath {
    param([Parameter(Mandatory = $true)][string]$RelativePath)
    return Join-Path $projectRoot $RelativePath
}

function Format-Decimal {
    param([double]$Value)
    return $Value.ToString("0.###", [System.Globalization.CultureInfo]::InvariantCulture)
}

function Format-Tag {
    param([double]$Value)
    return (Format-Decimal $Value).Replace("-", "m").Replace(".", "p")
}

function Ensure-Dir {
    param([Parameter(Mandatory = $true)][string]$RelativePath)
    $path = Resolve-ProjectPath $RelativePath
    New-Item -ItemType Directory -Path $path -Force | Out-Null
}

function Invoke-CondaPython {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$ScriptPath,
        [string[]]$ScriptArgs = @()
    )

    $printable = @($ScriptPath) + $ScriptArgs
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    Write-Host ("python " + ($printable -join " "))

    if ($DryRun) {
        return
    }

    & $runInConda $ScriptPath @ScriptArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Label (exit code $LASTEXITCODE)"
    }
}

function Test-EmbeddingCoverage {
    param(
        [Parameter(Mandatory = $true)][string]$Task,
        [Parameter(Mandatory = $true)][int[]]$Positions
    )

    foreach ($pos in $Positions) {
        $meta = Resolve-ProjectPath ("extraction/embeddings/{0}_{1}_pos{2}.meta.json" -f $Model, $Task, $pos)
        if (-not (Test-Path $meta)) {
            return $false
        }
    }
    return $true
}

function Add-AblationMetadata {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][double]$Alpha,
        [Parameter(Mandatory = $true)][double]$Delta
    )

    if ($DryRun) {
        return
    }

    $path = Resolve-ProjectPath $RelativePath
    $payload = Get-Content -Raw -Path $path | ConvertFrom-Json
    $payload | Add-Member -NotePropertyName "alpha" -NotePropertyValue $Alpha -Force
    $payload | Add-Member -NotePropertyName "delta" -NotePropertyValue $Delta -Force
    $payload | ConvertTo-Json -Depth 100 | Set-Content -Path $path -Encoding utf8
}

function Step-ShouldSkip {
    param([string]$RelativeOutput)
    if (-not $SkipExisting) {
        return $false
    }
    return (Test-Path (Resolve-ProjectPath $RelativeOutput))
}

Ensure-Dir "results"
Ensure-Dir "results/figures"
Ensure-Dir "results/ablation"
Ensure-Dir "data/datasets"

$kvAlphaTag = Format-Tag $MainItiAlphaKvpairs
$mdqaAlphaTag = Format-Tag $MainItiAlphaMdqa

$baselineKvOut = "results/baseline_kvpairs_verify_full_live.jsonl"
$baselineMdqaOut = "results/baseline_mdqa_verify_live.jsonl"
$itiKvOut = "results/iti_kvpairs_verify_live_a${kvAlphaTag}.jsonl"
$itiMdqaOut = "results/iti_mdqa_verify_live_a${mdqaAlphaTag}.jsonl"
$rerankMdqaOut = "results/rerank_mdqa_verify_live.jsonl"

$accuracyKvOut = "results/accuracy_kvpairs_verify_live_a${kvAlphaTag}.json"
$accuracyMdqaOut = "results/accuracy_mdqa_verify_live.json"
$causalKvOut = "results/causal_kvpairs_verify_full_fix.json"

$probeEvalKv = "probing/probes/${Model}_kvpairs_probe_eval.json"
$probeEvalMdqa = "probing/probes/${Model}_mdqa_probe_eval.json"

$kvDatasetPath = Resolve-ProjectPath $KVPairsDataset
$mdqaDatasetPath = Resolve-ProjectPath $MdqaDataset

if (-not $SkipDataGeneration) {
    $kvGenArgs = @(
        "--positions"
    ) + ($KVPairsPositions | ForEach-Object { "$_" }) + @(
        "--prompts-per-position", "$KVPairsPromptsPerPosition",
        "--output", $KVPairsDataset,
        "--seed", "$Seed"
    )
    Invoke-CondaPython -Label "Generate KVPairs Dataset" -ScriptPath "data/generate_kvpairs.py" -ScriptArgs $kvGenArgs
}

if ($RegenerateMdqaDataset) {
    $mdqaGenArgs = @(
        "--positions"
    ) + ($MdqaPositions | ForEach-Object { "$_" }) + @(
        "--prompts-per-position", "$MdqaPromptsPerPosition",
        "--num-docs", "$MdqaNumDocs",
        "--source", $MdqaSource,
        "--split", $MdqaSplit,
        "--max-source-examples", "$MdqaMaxSourceExamples",
        "--output", $MdqaDataset,
        "--seed", "$Seed"
    )

    if ($MdqaSource -eq "local") {
        if ([string]::IsNullOrWhiteSpace($MdqaQaJsonl)) {
            throw "MdqaSource=local requires -MdqaQaJsonl"
        }
        $mdqaGenArgs += @("--qa-jsonl", $MdqaQaJsonl)
    }

    Invoke-CondaPython -Label "Generate MDQA Dataset" -ScriptPath "data/generate_mdqa.py" -ScriptArgs $mdqaGenArgs
}

if (-not $DryRun) {
    if (-not (Test-Path $kvDatasetPath)) {
        throw "KVPairs dataset not found: $kvDatasetPath"
    }
    if (-not (Test-Path $mdqaDatasetPath)) {
        throw "MDQA dataset not found: $mdqaDatasetPath"
    }
}

if (-not (Step-ShouldSkip $baselineKvOut)) {
    Invoke-CondaPython -Label "Baseline Generation (KVPairs)" -ScriptPath "iti/run_baseline_generation.py" -ScriptArgs @(
        "--task", "kvpairs",
        "--model", $Model,
        "--input-jsonl", $KVPairsDataset,
        "--output-jsonl", $baselineKvOut,
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--max-new-tokens", "$MaxNewTokens",
        "--seed", "$Seed"
    )
}

if (-not (Step-ShouldSkip $causalKvOut)) {
    Invoke-CondaPython -Label "Causal Mediation (KVPairs)" -ScriptPath "causal/causal_mediation.py" -ScriptArgs @(
        "--task", "kvpairs",
        "--model", $Model,
        "--generation-jsonl", $baselineKvOut,
        "--max-pairs", "200",
        "--max-input-tokens", "$MaxInputTokens",
        "--max-new-tokens", "$MaxNewTokens",
        "--output-json", $causalKvOut,
        "--seed", "$Seed"
    )
}

if (-not ($SkipExisting -and (Test-EmbeddingCoverage -Task "kvpairs" -Positions $KVPairsPositions))) {
    $kvExtractArgs = @(
        "--task", "kvpairs",
        "--model", $Model,
        "--input-jsonl", $KVPairsDataset,
        "--positions"
    ) + ($KVPairsPositions | ForEach-Object { "$_" }) + @(
        "--max-prompts", "$ExtractionMaxPromptsPerPosition",
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--seed", "$Seed"
    )
    Invoke-CondaPython -Label "Extract Embeddings (KVPairs)" -ScriptPath "extraction/extract_embeddings.py" -ScriptArgs $kvExtractArgs
}

if (-not ($SkipExisting -and (Test-EmbeddingCoverage -Task "mdqa" -Positions $MdqaPositions))) {
    $mdqaExtractArgs = @(
        "--task", "mdqa",
        "--model", $Model,
        "--input-jsonl", $MdqaDataset,
        "--positions"
    ) + ($MdqaPositions | ForEach-Object { "$_" }) + @(
        "--max-prompts", "$ExtractionMaxPromptsPerPosition",
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--seed", "$Seed"
    )
    Invoke-CondaPython -Label "Extract Embeddings (MDQA)" -ScriptPath "extraction/extract_embeddings.py" -ScriptArgs $mdqaExtractArgs
}

$liveGapPng = "results/figures/probe_vs_generation_live.png"

if (-not (Step-ShouldSkip $probeEvalKv)) {
    $kvProbeTrainArgs = @(
        "--task", "kvpairs",
        "--model", $Model,
        "--positions"
    ) + ($KVPairsPositions | ForEach-Object { "$_" }) + @(
        "--max-prompts-per-position", "$ExtractionMaxPromptsPerPosition",
        "--runs", "$ProbeRuns",
        "--seed", "$Seed",
        "--live-gap-png", $liveGapPng,
        "--generation-layer-json", $causalKvOut
    )
    Invoke-CondaPython -Label "Train Probes (KVPairs)" -ScriptPath "probing/train_probes.py" -ScriptArgs $kvProbeTrainArgs

    $kvProbeEvalArgs = @(
        "--task", "kvpairs",
        "--model", $Model,
        "--positions"
    ) + ($KVPairsPositions | ForEach-Object { "$_" }) + @(
        "--max-prompts-per-position", "$ExtractionMaxPromptsPerPosition",
        "--seed", "$Seed"
    )
    Invoke-CondaPython -Label "Evaluate Probes (KVPairs)" -ScriptPath "probing/evaluate_probes.py" -ScriptArgs $kvProbeEvalArgs
}

if (-not (Step-ShouldSkip $probeEvalMdqa)) {
    $mdqaProbeTrainArgs = @(
        "--task", "mdqa",
        "--model", $Model,
        "--positions"
    ) + ($MdqaPositions | ForEach-Object { "$_" }) + @(
        "--max-prompts-per-position", "$ExtractionMaxPromptsPerPosition",
        "--runs", "$ProbeRuns",
        "--seed", "$Seed"
    )
    Invoke-CondaPython -Label "Train Probes (MDQA)" -ScriptPath "probing/train_probes.py" -ScriptArgs $mdqaProbeTrainArgs

    $mdqaProbeEvalArgs = @(
        "--task", "mdqa",
        "--model", $Model,
        "--positions"
    ) + ($MdqaPositions | ForEach-Object { "$_" }) + @(
        "--max-prompts-per-position", "$ExtractionMaxPromptsPerPosition",
        "--seed", "$Seed"
    )
    Invoke-CondaPython -Label "Evaluate Probes (MDQA)" -ScriptPath "probing/evaluate_probes.py" -ScriptArgs $mdqaProbeEvalArgs
}

if (-not (Step-ShouldSkip $baselineMdqaOut)) {
    Invoke-CondaPython -Label "Baseline Generation (MDQA)" -ScriptPath "iti/run_baseline_generation.py" -ScriptArgs @(
        "--task", "mdqa",
        "--model", $Model,
        "--input-jsonl", $MdqaDataset,
        "--output-jsonl", $baselineMdqaOut,
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--max-new-tokens", "$MaxNewTokens",
        "--seed", "$Seed"
    )
}

if (-not (Step-ShouldSkip $itiKvOut)) {
    Invoke-CondaPython -Label "ITI Generation (KVPairs)" -ScriptPath "iti/run_iti_generation.py" -ScriptArgs @(
        "--task", "kvpairs",
        "--model", $Model,
        "--mode", "iti",
        "--input-jsonl", $KVPairsDataset,
        "--output-jsonl", $itiKvOut,
        "--alpha", (Format-Decimal $MainItiAlphaKvpairs),
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--max-new-tokens", "$MaxNewTokens",
        "--seed", "$Seed"
    )
}

if (-not (Step-ShouldSkip $itiMdqaOut)) {
    Invoke-CondaPython -Label "ITI Generation (MDQA)" -ScriptPath "iti/run_iti_generation.py" -ScriptArgs @(
        "--task", "mdqa",
        "--model", $Model,
        "--mode", "iti",
        "--input-jsonl", $MdqaDataset,
        "--output-jsonl", $itiMdqaOut,
        "--alpha", (Format-Decimal $MainItiAlphaMdqa),
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--max-new-tokens", "$MaxNewTokens",
        "--seed", "$Seed"
    )
}

if (-not (Step-ShouldSkip $rerankMdqaOut)) {
    Invoke-CondaPython -Label "Rerank Generation (MDQA)" -ScriptPath "iti/run_iti_generation.py" -ScriptArgs @(
        "--task", "mdqa",
        "--model", $Model,
        "--mode", "rerank",
        "--input-jsonl", $MdqaDataset,
        "--output-jsonl", $rerankMdqaOut,
        "--batch-size", "$BatchSize",
        "--max-input-tokens", "$MaxInputTokens",
        "--max-new-tokens", "$MaxNewTokens",
        "--seed", "$Seed"
    )
}

Invoke-CondaPython -Label "Compute Accuracy (KVPairs)" -ScriptPath "evaluation/compute_accuracy.py" -ScriptArgs @(
    "--task", "kvpairs",
    "--baseline-jsonl", $baselineKvOut,
    "--iti-jsonl", $itiKvOut,
    "--output-json", $accuracyKvOut
)

Invoke-CondaPython -Label "Compute Accuracy (MDQA)" -ScriptPath "evaluation/compute_accuracy.py" -ScriptArgs @(
    "--task", "mdqa",
    "--baseline-jsonl", $baselineMdqaOut,
    "--iti-jsonl", $itiMdqaOut,
    "--rerank-jsonl", $rerankMdqaOut,
    "--allow-missing-positions",
    "--output-json", $accuracyMdqaOut
)

foreach ($alpha in $AblationAlphas) {
    foreach ($delta in $AblationDeltas) {
        $alphaTag = Format-Tag $alpha
        $deltaTag = Format-Tag $delta
        $itiAblationOut = "results/ablation/iti_mdqa_a${alphaTag}_d${deltaTag}.jsonl"
        $accAblationOut = "results/ablation/acc_mdqa_a${alphaTag}_d${deltaTag}.json"

        if (-not (Step-ShouldSkip $itiAblationOut)) {
            Invoke-CondaPython -Label "Ablation ITI MDQA (alpha=$(Format-Decimal $alpha), delta=$(Format-Decimal $delta))" -ScriptPath "iti/run_iti_generation.py" -ScriptArgs @(
                "--task", "mdqa",
                "--model", $Model,
                "--mode", "iti",
                "--input-jsonl", $MdqaDataset,
                "--output-jsonl", $itiAblationOut,
                "--alpha", (Format-Decimal $alpha),
                "--delta", (Format-Decimal $delta),
                "--batch-size", "$BatchSize",
                "--max-input-tokens", "$MaxInputTokens",
                "--max-new-tokens", "$MaxNewTokens",
                "--seed", "$Seed"
            )
        }

        Invoke-CondaPython -Label "Ablation Accuracy MDQA (alpha=$(Format-Decimal $alpha), delta=$(Format-Decimal $delta))" -ScriptPath "evaluation/compute_accuracy.py" -ScriptArgs @(
            "--task", "mdqa",
            "--baseline-jsonl", $baselineMdqaOut,
            "--iti-jsonl", $itiAblationOut,
            "--allow-missing-positions",
            "--output-json", $accAblationOut
        )
        Add-AblationMetadata -RelativePath $accAblationOut -Alpha $alpha -Delta $delta
    }
}

Invoke-CondaPython -Label "Plot U-Curve (KVPairs PDF)" -ScriptPath "evaluation/plot_ucurve.py" -ScriptArgs @(
    "--accuracy-json", $accuracyKvOut,
    "--probe-eval-json", $probeEvalKv,
    "--output-pdf", "results/figures/ucurve_kvpairs_verify.pdf",
    "--title", "U-Curve Comparison (KVPairs)"
)

Invoke-CondaPython -Label "Generate Required Figures" -ScriptPath "evaluation/generate_required_figures.py" -ScriptArgs @(
    "--accuracy-mdqa", $accuracyMdqaOut,
    "--accuracy-kvpairs", $accuracyKvOut,
    "--probe-eval-mdqa", $probeEvalMdqa,
    "--probe-eval-kvpairs", $probeEvalKv,
    "--ablation-glob-dir", "results/ablation",
    "--causal-json", $causalKvOut,
    "--output-dir", "results/figures"
)

Invoke-CondaPython -Label "Plot Ablation Heatmap" -ScriptPath "evaluation/ablation.py" -ScriptArgs @(
    "--input-glob", "results/ablation/acc_mdqa_a*_d*.json",
    "--output-png", "results/figures/alpha_delta_heatmap.png"
)

Write-Host "`nAll result-generation stages completed." -ForegroundColor Green
Write-Host "Main outputs:"
Write-Host "- $accuracyKvOut"
Write-Host "- $accuracyMdqaOut"
Write-Host "- $causalKvOut"
Write-Host "- results/figures"