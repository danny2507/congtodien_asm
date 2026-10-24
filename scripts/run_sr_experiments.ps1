param([switch]$ReuseOCR)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$projectPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run scripts/setup.ps1 first' }
& $projectPython -m meterread.preparation.download_extra_datasets
if ($LASTEXITCODE -ne 0) { throw 'Extra dataset download failed' }
& $projectPython -m meterread.preparation.prepare_extra
if ($LASTEXITCODE -ne 0) { throw 'Extra dataset preparation failed' }
& $projectPython -m meterread.preparation.download_realesrgan
if ($LASTEXITCODE -ne 0) { throw 'Pretrained SR download failed' }
& $projectPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
if (-not $ReuseOCR) {
    & $projectPython -m meterread.training.recognizer --manifest data/processed/extra_dbortnik/manifest.csv --output runs/extended_recognizer_v2 --epochs 8 --synthetic-train 4096 --synthetic-val 256 --seed 142
    if ($LASTEXITCODE -ne 0) { throw 'Extended OCR training failed' }
}
if (-not (Test-Path -LiteralPath 'runs/extended_recognizer_v2/recognizer.pt')) { throw 'Missing extended OCR checkpoint' }
$experimentProfiles = @('sr_mixed', 'sr_mixed_seed237', 'sr_joint_mixed')
foreach ($experimentProfile in $experimentProfiles) {
    & $projectPython -m meterread.training.super_resolution --config "configs/$experimentProfile.json" --output "runs/$experimentProfile"
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $experimentProfile" }
    $evaluationArgs = @('-m', 'meterread.evaluation.super_resolution', '--config', "configs/$experimentProfile.json", '--run', "runs/$experimentProfile",
        '--cases', '384', '--calibration-cases', '384', '--levels', '0,1,2,3,4,5', '--frames', '5',
        '--manifest', 'data/processed/extra_yamaton/manifest.csv', '--manifest', 'data/processed/real_water/manifest.csv')
    if ($experimentProfile -eq 'sr_mixed') {
        $evaluationArgs += @('--pretrained-x2', 'data/pretrained/RealESRGAN_x2plus.pth')
    }
    & $projectPython @evaluationArgs
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $experimentProfile" }
}
& $projectPython -m meterread.reporting.report_sr_results --run runs/sr_mixed --run runs/sr_mixed_seed237 --run runs/sr_joint_mixed --output reports/2026-10-14_RESULTS_SR.md
if ($LASTEXITCODE -ne 0) { throw 'SR report failed' }
Write-Output 'Completed: reports/2026-10-14_RESULTS_SR.md'
