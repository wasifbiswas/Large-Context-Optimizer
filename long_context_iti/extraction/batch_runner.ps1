param(
    [ValidateSet('mistral', 'llama')]
    [string]$Model = 'mistral',
    [int]$MaxInputTokens = 512,
    [int]$BatchSize = 1,
    [string]$CondaPrefix = ''
)

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
$logDir = Join-Path $scriptDir 'logs'

if (-not $CondaPrefix) {
    $CondaPrefix = Join-Path (Split-Path -Parent $projectRoot) '.conda'
}

if (-not (Test-Path $CondaPrefix)) {
    throw "Conda environment path not found: $CondaPrefix"
}

$condaExe = $env:CONDA_EXE
if (-not $condaExe) {
    $condaCmd = Get-Command conda -ErrorAction SilentlyContinue
    if ($condaCmd) {
        $condaExe = $condaCmd.Source
    }
}

if (-not $condaExe) {
    $candidateCondaPaths = @(
        (Join-Path $env:USERPROFILE 'anaconda3\Scripts\conda.exe'),
        (Join-Path $env:USERPROFILE 'anaconda3\condabin\conda.bat'),
        (Join-Path $env:USERPROFILE 'miniconda3\Scripts\conda.exe'),
        (Join-Path $env:USERPROFILE 'miniconda3\condabin\conda.bat'),
        'C:\ProgramData\anaconda3\Scripts\conda.exe',
        'C:\ProgramData\anaconda3\condabin\conda.bat',
        'C:\ProgramData\miniconda3\Scripts\conda.exe',
        'C:\ProgramData\miniconda3\condabin\conda.bat'
    )
    foreach ($candidate in $candidateCondaPaths) {
        if (Test-Path $candidate) {
            $condaExe = $candidate
            break
        }
    }
}

if (-not $condaExe) {
    throw 'Unable to find a conda executable. Set CONDA_EXE or install Anaconda/Miniconda.'
}

if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}

function Invoke-ExtractionWithGpuLogging {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Task,
        [Parameter(Mandatory = $true)]
        [string]$ModelAlias
    )

    $runLog = Join-Path $logDir ("{0}_{1}_run.log" -f $ModelAlias, $Task)
    $gpuLog = Join-Path $logDir ("{0}_{1}_gpu.log" -f $ModelAlias, $Task)

    "[$(Get-Date -Format o)] Starting task=$Task model=$ModelAlias" | Out-File -FilePath $runLog -Encoding utf8 -Append

    $processArgs = @(
        'run',
        '-p', $CondaPrefix,
        '--no-capture-output',
        'python',
        'extraction/extract_embeddings.py',
        '--task', $Task,
        '--model', $ModelAlias,
        '--batch-size', $BatchSize,
        '--max-input-tokens', $MaxInputTokens
    )
    $proc = Start-Process -FilePath $condaExe -ArgumentList $processArgs -WorkingDirectory $projectRoot -RedirectStandardOutput $runLog -RedirectStandardError $runLog -PassThru

    while (-not $proc.HasExited) {
        try {
            $stats = nvidia-smi --query-gpu=timestamp, name, memory.used, memory.total, utilization.gpu, temperature.gpu --format=csv, noheader, nounits
            if ($stats) {
                $stats | Out-File -FilePath $gpuLog -Encoding utf8 -Append
            }
        }
        catch {
            "[$(Get-Date -Format o)] nvidia-smi failed: $($_.Exception.Message)" | Out-File -FilePath $gpuLog -Encoding utf8 -Append
        }
        Start-Sleep -Seconds 60
        $proc.Refresh()
    }

    if ($proc.ExitCode -ne 0) {
        throw "Extraction failed for task=$Task with exit code $($proc.ExitCode)"
    }

    "[$(Get-Date -Format o)] Finished task=$Task exit_code=$($proc.ExitCode)" | Out-File -FilePath $runLog -Encoding utf8 -Append
}

Invoke-ExtractionWithGpuLogging -Task 'kvpairs' -ModelAlias $Model
Invoke-ExtractionWithGpuLogging -Task 'mdqa' -ModelAlias $Model

Write-Output "All extraction tasks completed for model=$Model (max_input_tokens=$MaxInputTokens batch_size=$BatchSize)"
