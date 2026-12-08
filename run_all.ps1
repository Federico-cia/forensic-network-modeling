param(
    [ValidateSet("demo", "study", "full")][string]$Profile = "study",
    [string]$RscriptPath
)
$ErrorActionPreference = "Stop"
if (-not $RscriptPath) {
    $onPath = Get-Command Rscript -ErrorAction SilentlyContinue
    if ($onPath) {
        $RscriptPath = $onPath.Source
    } else {
        $installed = Get-ChildItem (Join-Path $env:ProgramFiles "R") -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^R-\d+\.\d+\.\d+$' } |
            Sort-Object { [version]($_.Name.Substring(2)) } -Descending | Select-Object -First 1
        if (-not $installed) { throw "Install R or pass its Rscript.exe path with -RscriptPath." }
        $RscriptPath = Join-Path $installed.FullName "bin/Rscript.exe"
    }
}
Push-Location $PSScriptRoot
try {
    & $RscriptPath run_all.R $Profile
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

