param([string]$PythonExe = "$PSScriptRoot/.venv/Scripts/python.exe")
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    function Invoke-ProjectStage {
        param([string[]]$StageArguments)
        & $PythonExe @StageArguments
        if ($LASTEXITCODE -ne 0) { throw "Stage failed: $($StageArguments -join ' ')" }
    }
    Invoke-ProjectStage @('check_invariants.py')
    Invoke-ProjectStage @('download_model.py')
    Invoke-ProjectStage @('lexical.py', '--mode', 'all')
    Invoke-ProjectStage @('reviewaware.py', '--mode', 'all')
    Invoke-ProjectStage @('rerank.py', '--variant', 'enhanced')
    Invoke-ProjectStage @('dense.py', '--mode', 'all')
    Invoke-ProjectStage @('adapter.py')
    Invoke-ProjectStage @('rerank.py', '--variant', 'adapter')
    Invoke-ProjectStage @('finalize.py')
    Invoke-ProjectStage @('verify_submission.py', 'output/2025320605_final.csv')
} finally {
    Pop-Location
}
