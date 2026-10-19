param([string]$PythonExe = "$PSScriptRoot/.venv/Scripts/python.exe")
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    function Invoke-ProjectStage {
        param([string[]]$StageArguments)
        & $PythonExe @StageArguments
        if ($LASTEXITCODE -ne 0) { throw "Stage failed: $($StageArguments -join ' ')" }
    }
    Invoke-ProjectStage -StageArguments @('check_invariants.py')
    Invoke-ProjectStage -StageArguments @('download_model.py')
    Invoke-ProjectStage -StageArguments @('lexical.py', '--mode', 'all')
    Invoke-ProjectStage -StageArguments @('reviewaware.py', '--mode', 'all')
    Invoke-ProjectStage -StageArguments @('rerank.py', '--variant', 'enhanced')
    Invoke-ProjectStage -StageArguments @('dense.py', '--mode', 'all')
    Invoke-ProjectStage -StageArguments @('adapter.py')
    Invoke-ProjectStage -StageArguments @('category.py')
    Invoke-ProjectStage -StageArguments @('rerank.py', '--variant', 'adapter')
    Invoke-ProjectStage -StageArguments @('rare.py', '--mode', 'dev')
    Invoke-ProjectStage -StageArguments @('finalize.py')
    Invoke-ProjectStage -StageArguments @('verify_submission.py', 'output/2025320605_final.csv')
    Invoke-ProjectStage -StageArguments @('audit_delivery.py')
} finally {
    Pop-Location
}
