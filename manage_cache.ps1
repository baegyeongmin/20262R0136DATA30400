param([ValidateSet('Status','Prepare','Clean')][string]$Mode = 'Status')
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$cacheRoot = [IO.Path]::GetFullPath((Join-Path $projectRoot 'cache'))
$cachePrefix = $cacheRoot.TrimEnd('\') + '\'
$projectPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
function Invoke-Stage([string[]]$StageArguments) {
    & $projectPython @StageArguments
    if ($LASTEXITCODE -ne 0) { throw "Cache stage failed: $StageArguments" }
}
function Assert-CacheFile([string]$Path, [switch]$AllowDirectory) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if (-not $absolute.StartsWith($cachePrefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Outside cache: $absolute" }
    $item = Get-Item -LiteralPath $absolute -Force
    if ($item.PSIsContainer -and -not $AllowDirectory) { throw "Expected a file: $absolute" }
    $ancestorPath = $absolute
    while ($ancestorPath -and $ancestorPath -ne $projectRoot) {
        $ancestor = Get-Item -LiteralPath $ancestorPath -Force
        if ($ancestor.LinkType) { throw "Linked path is not eligible: $absolute" }
        $ancestorPath = Split-Path -Parent $ancestor.FullName
    }
    return $item
}
Push-Location $projectRoot
try {
    if ($Mode -eq 'Status') { Invoke-Stage @('compact_cache.py','status'); return }
    if ($Mode -eq 'Prepare') {
        if (-not (Test-Path -LiteralPath (Join-Path $cacheRoot 'active_submission.zip'))) { Invoke-Stage @('compact_cache.py','build') }
        Invoke-Stage @('reproduce_submission.py')
        Invoke-Stage @('compact_cache.py','plan')
        return
    }
    if (-not (Test-Path -LiteralPath (Join-Path $cacheRoot 'active_submission.zip'))) {
        Write-Output 'Active cache was deleted. Nothing is eligible for automatic cleanup without a newly verified archive.'
        return
    }
    Invoke-Stage @('compact_cache.py','plan')
    $plan = Get-Content -LiteralPath (Join-Path $projectRoot 'output/cache_cleanup_plan.json') -Raw | ConvertFrom-Json
    if ([IO.Path]::GetFullPath($plan.cache_root) -ne $cacheRoot) { throw 'Unexpected cache root' }
    $retained = Assert-CacheFile $plan.retained_archive
    if ($retained.FullName -ne (Join-Path $cacheRoot 'active_submission.zip')) { throw 'Unexpected retained archive' }
    if ((Get-FileHash -LiteralPath $retained.FullName -Algorithm SHA256).Hash -ne $plan.retained_sha256) { throw 'Retained archive changed' }
    # Validate ALL concrete targets before deleting any file. Never delete recursively.
    foreach ($entry in $plan.files) {
        $item = Assert-CacheFile $entry.path
        if ($item.FullName -eq $retained.FullName) { throw 'Retained archive appeared in deletion plan' }
        $modified = ([DateTimeOffset]$item.LastWriteTimeUtc).ToUnixTimeMilliseconds()
        if ($item.Length -ne $entry.bytes -or $modified -ne $entry.mtime_unix_ms) { throw "Cache file changed: $($entry.path)" }
    }
    $removed = [Collections.Generic.List[string]]::new();[long]$freed = 0
    try {
        foreach ($entry in $plan.files) {
            $item = Assert-CacheFile $entry.path
            if ($item.Length -ne $entry.bytes -or ([DateTimeOffset]$item.LastWriteTimeUtc).ToUnixTimeMilliseconds() -ne $entry.mtime_unix_ms) { throw 'Cache changed during cleanup' }
            Remove-Item -LiteralPath $item.FullName -Force
            $removed.Add($entry.path);$freed += $entry.bytes
        }
        foreach ($directory in $plan.empty_directory_candidates) {
            $absolute = [IO.Path]::GetFullPath($directory)
            if (-not $absolute.StartsWith($cachePrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Directory outside cache' }
            if (Test-Path -LiteralPath $absolute) {
                $item = Assert-CacheFile $absolute -AllowDirectory
                if (@(Get-ChildItem -LiteralPath $absolute -Force).Count -eq 0) { Remove-Item -LiteralPath $absolute -Force }
            }
        }
    } finally {
        $receiptPath = Join-Path $projectRoot 'output/cache_cleanup_receipt.json'
        if ($removed.Count -gt 0 -or -not (Test-Path -LiteralPath $receiptPath)) {
          @{mode='inference_only';removed_files=$removed;deleted_bytes=$freed;retained_archive=$retained.FullName;
          retained_sha256=$plan.retained_sha256;retained_bytes=$retained.Length;verified_csv_sha256=$plan.verified_csv_sha256} |
            ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $receiptPath -Encoding utf8
        }
    }
    Write-Output "Cache cleanup complete: $($removed.Count) files removed; $freed bytes freed; $($retained.Length) bytes retained."
} finally { Pop-Location }
