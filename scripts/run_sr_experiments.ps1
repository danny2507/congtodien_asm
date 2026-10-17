param([switch]$ReuseOCR)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$projectPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run scripts/setup.ps1 first' }
& $projectPython scripts/download_extra_datasets.py
if ($LASTEXITCODE -ne 0) { throw 'Extra dataset download failed' }
& $projectPython scripts/prepare_extra.py
if ($LASTEXITCODE -ne 0) { throw 'Extra dataset preparation failed' }
& $projectPython scripts/download_realesrgan.py
if ($LASTEXITCODE -ne 0) { throw 'Pretrained SR download failed' }
& $projectPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
if (-not $ReuseOCR) {
    & $projectPython scripts/train_extended_recognizer.py --manifest data/processed/extra_dbortnik/manifest.csv --output runs/extended_recognizer_v2 --epochs 8 --synthetic-train 4096 --synthetic-val 256 --seed 142
    if ($LASTEXITCODE -ne 0) { throw 'Extended OCR training failed' }
}
if (-not (Test-Path -LiteralPath 'runs/extended_recognizer_v2/recognizer.pt')) { throw 'Missing extended OCR checkpoint' }
$experimentProfiles = @('sr_mixed', 'sr_mixed_seed237', 'sr_joint_mixed')
foreach ($experimentProfile in $experimentProfiles) {
    & $projectPython -m meterread.train_sr --config "configs/$experimentProfile.json" --output "runs/$experimentProfile"
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $experimentProfile" }
    $evaluationArgs = @('-m', 'meterread.evaluate_sr', '--config', "configs/$experimentProfile.json", '--run', "runs/$experimentProfile",
        '--cases', '384', '--calibration-cases', '384', '--levels', '0,1,2,3,4,5', '--frames', '5',
        '--manifest', 'data/processed/extra_yamaton/manifest.csv', '--manifest', 'data/processed/real_water/manifest.csv')
    if ($experimentProfile -eq 'sr_mixed') {
        $evaluationArgs += @('--pretrained-x2', 'data/pretrained/RealESRGAN_x2plus.pth')
    }
    & $projectPython @evaluationArgs
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $experimentProfile" }
}
& $projectPython scripts/report_sr_results.py --run runs/sr_mixed --run runs/sr_mixed_seed237 --run runs/sr_joint_mixed --output RESULTS_SR.md
if ($LASTEXITCODE -ne 0) { throw 'SR report failed' }
Write-Output 'Completed: RESULTS_SR.md'
