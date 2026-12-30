# Single-command evaluation pipeline runner (Windows PowerShell 5.1 compatible)
# Runs Playability + Trajectory + TruLens GPA Judge + Composite Scorer via .venv
# and atomically writes eval_results/summary.txt and eval_results/grades.jsonl.
#
# Examples:
#   .\run_eval.ps1
#   .\run_eval.ps1 --offline --output-dir eval/traces/_scratch/eval_results
#   .\run_eval.ps1 --skip-judge --tasks pong calculator --output-dir eval/traces/_scratch/eval_results
#   .\run_eval.ps1 --collect --repetitions 1

$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RunnerPy = Join-Path $RepoRoot "run_eval.py"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment Python not found at '$VenvPython'."
    exit 1
}

if (-not (Test-Path $RunnerPy)) {
    Write-Error "Evaluation runner script not found at '$RunnerPy'."
    exit 1
}

$JudgeKeyVars = @("GEMINI_API_KEY", "GOOGLE_API_KEY", "EVAL_JUDGE_API_KEY")
$IsOffline = ($args -contains "--offline") -or ($args -contains "--skip-judge")

# Hydrate Gemini judge API key from Windows User/Machine environment ONLY when:
# 1. Live judging is active (never expose cloud API keys during --offline / --skip-judge), AND
# 2. NO judge API key variable is already explicitly set in the current Process scope
#    (preserving caller precedence, e.g. Process EVAL_JUDGE_API_KEY over User GEMINI_API_KEY).
if (-not $IsOffline) {
    $HasProcessKey = $false
    foreach ($varName in $JudgeKeyVars) {
        $procVal = [Environment]::GetEnvironmentVariable($varName, "Process")
        if (-not [string]::IsNullOrWhiteSpace($procVal)) {
            $HasProcessKey = $true
            break
        }
    }

    if (-not $HasProcessKey) {
        foreach ($varName in $JudgeKeyVars) {
            $userVal = [Environment]::GetEnvironmentVariable($varName, "User")
            if (-not [string]::IsNullOrWhiteSpace($userVal)) {
                [Environment]::SetEnvironmentVariable($varName, $userVal, "Process")
            }
            else {
                $machVal = [Environment]::GetEnvironmentVariable($varName, "Machine")
                if (-not [string]::IsNullOrWhiteSpace($machVal)) {
                    [Environment]::SetEnvironmentVariable($varName, $machVal, "Process")
                }
            }
        }
    }
}

$exitCode = 1
Push-Location $RepoRoot
try {
    & $VenvPython $RunnerPy @args
    if ($null -ne $LASTEXITCODE) {
        $exitCode = $LASTEXITCODE
    }
}
finally {
    Pop-Location
}

exit $exitCode
