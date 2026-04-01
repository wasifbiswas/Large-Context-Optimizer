param(
    [Parameter(Mandatory = $true)]
    [string]$ScriptPath,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$condaPrefix = Join-Path (Split-Path -Parent $projectRoot) '.conda'

if (-not (Test-Path $condaPrefix)) {
    throw "Conda environment path not found: $condaPrefix"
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

$cmdArgs = @('run', '-p', $condaPrefix, '--no-capture-output', 'python', $ScriptPath)
if ($ScriptArgs) {
    $cmdArgs += $ScriptArgs
}

Push-Location $projectRoot
try {
    & $condaExe @cmdArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
