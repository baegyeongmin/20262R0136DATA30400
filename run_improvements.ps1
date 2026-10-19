$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
    function Invoke-Stage {
        param([string[]]$StageArguments)
        & $projectPython @StageArguments
        if ($LASTEXITCODE -ne 0) { throw "Improvement stage failed with exit code $LASTEXITCODE" }
    }
    # Run run_experiments.ps1 first to create the original models and features.
    Invoke-Stage -StageArguments @('improve.py', '--stage', 'dev')
    Invoke-Stage -StageArguments @('-c', 'import joblib; from common import *; from consensus import retrieve; c,t,_=load_data(include_test=False); _,d,_=split_indices(t); s=joblib.load(CACHE/"rare.joblib"); [retrieve(s,[t[i] for i in d],"dev",m) for m in ["balanced","presence","strong_idf"]]')
    Invoke-Stage -StageArguments @('ensemble.py', '--stage', 'dev')
    Invoke-Stage -StageArguments @('improve.py', '--stage', 'finish')
    Invoke-Stage -StageArguments @('ensemble.py', '--stage', 'finish')
    Invoke-Stage -StageArguments @('audit_improvements.py')
}
finally { Pop-Location }
