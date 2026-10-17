param(
    [ValidateSet('smoke', 'pilot')]
    [string]$Profile = 'smoke',
    [switch]$WithEasyOCR,
    [switch]$WithRealData
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$projectPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run scripts/setup.ps1 first' }
$runPath = "runs/$Profile"
$configPath = "configs/$Profile.json"
$cases = if ($Profile -eq 'smoke') { 4 } else { 32 }
$draws = if ($Profile -eq 'smoke') { 4 } else { 8 }
$levels = if ($Profile -eq 'smoke') { '0,2,5' } else { '0,1,2,3,4,5' }

& $projectPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
& $projectPython -m meterread.training.pilot --config $configPath --output $runPath
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
$evaluationArgs = @('-m', 'meterread.evaluation.pilot', '--config', $configPath, '--run', $runPath,
    '--cases', "$cases", '--calibration-cases', "$cases", '--levels', $levels, '--k', "$draws")
if ($WithEasyOCR) { $evaluationArgs += '--easyocr' }
& $projectPython @evaluationArgs
if ($LASTEXITCODE -ne 0) { throw 'Synthetic evaluation failed' }
if ($WithRealData) {
    & $projectPython -m meterread.preparation.download_datasets
    if ($LASTEXITCODE -ne 0) { throw 'Dataset download failed' }
    & $projectPython -m meterread.preparation.prepare_real
    if ($LASTEXITCODE -ne 0) { throw 'Real crop preparation failed' }
    $realArgs = @('-m', 'meterread.evaluation.pilot', '--config', $configPath, '--run', $runPath,
        '--output', "$runPath/real_evaluation", '--manifest', 'data/processed/real_water/manifest.csv', '--k', "$draws")
    if ($WithEasyOCR) { $realArgs += '--easyocr' }
    & $projectPython @realArgs
    if ($LASTEXITCODE -ne 0) { throw 'Real evaluation failed' }
}
& $projectPython -m meterread.reporting.report_results --run $runPath --output "$runPath/RESULTS.md"
if ($LASTEXITCODE -ne 0) { throw 'Result report failed' }
Write-Output "Completed: $runPath/RESULTS.md"
