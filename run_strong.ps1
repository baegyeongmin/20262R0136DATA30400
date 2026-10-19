$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
    function Invoke-Stage {
        param([string[]]$StageArguments)
        & $projectPython @StageArguments
        if ($LASTEXITCODE -ne 0) { throw "Strong-model stage failed with exit code $LASTEXITCODE" }
    }
    # First run run_experiments.ps1 and run_improvements.ps1.
    Invoke-Stage -StageArguments @('learned_words.py', '--stage', 'dev')
    Invoke-Stage -StageArguments @('learned_words.py', '--stage', 'finish')
    Invoke-Stage -StageArguments @('word_crossfit.py')
    Invoke-Stage -StageArguments @('crossfit_rank.py', '--stage', 'dev')
    Invoke-Stage -StageArguments @('-c', 'import joblib; from common import *; from rare import retrieve; from consensus import retrieve as presence; c,t,_=load_data(include_test=False); s=joblib.load(CACHE/"rare.joblib"); retrieve(s,t,"train"); presence(s,t,"train","presence")')
    Invoke-Stage -StageArguments @('expanded_rank.py', '--stage', 'dev')
    Invoke-Stage -StageArguments @('strong_select.py', '--stage', 'dev')
    $selection = Get-Content -LiteralPath 'output/strong_selection.json' -Raw | ConvertFrom-Json
    if ($selection.best.weights.crossfit) { Invoke-Stage -StageArguments @('crossfit_rank.py', '--stage', 'finish') }
    if ($selection.best.weights.expanded) { Invoke-Stage -StageArguments @('expanded_rank.py', '--stage', 'finish') }
    Invoke-Stage -StageArguments @('strong_select.py', '--stage', 'finish')
    Invoke-Stage -StageArguments @('strong_validate.py')
}
finally { Pop-Location }
