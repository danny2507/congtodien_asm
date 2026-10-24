param(
    [string]$DrawioExe = "artifacts/tools/drawio/app/draw.io.exe"
)
$ErrorActionPreference = 'Stop'
$reportRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $reportRoot
$reportPython = Join-Path $reportRoot '.venv/Scripts/python.exe'
& $reportPython '-m' 'meterread.reporting.build_report_visuals'
if ($LASTEXITCODE -ne 0) { throw 'Figure generation failed.' }
if (Test-Path -LiteralPath 'runs/real_attacks/summary.json') {
    & $reportPython '-m' 'meterread.reporting.report_real_attacks'
    if ($LASTEXITCODE -ne 0) { throw 'Real-photo attack report failed.' }
}
if (Test-Path -LiteralPath 'runs/real_history/summary.json') {
    & $reportPython '-m' 'meterread.reporting.report_real_history'
    if ($LASTEXITCODE -ne 0) { throw 'Real-photo history report failed.' }
}
if (Test-Path -LiteralPath 'runs/realesrgan_finetune/history_evaluation/summary.json') {
    & $reportPython '-m' 'meterread.reporting.report_realesrgan_finetune'
    if ($LASTEXITCODE -ne 0) { throw 'Real-ESRGAN fine-tuning report failed.' }
}
if (Test-Path -LiteralPath 'runs/quanhui_alignment/summary.json') {
    & $reportPython '-m' 'meterread.reporting.report_quanhui_alignment'
    if ($LASTEXITCODE -ne 0) { throw 'Quanhui alignment ablation report failed.' }
}
if (Test-Path -LiteralPath 'runs/history_abstention/summary.json') {
    & $reportPython '-m' 'meterread.reporting.report_history_abstention'
    if ($LASTEXITCODE -ne 0) { throw 'History abstention report failed.' }
}
if (-not (Test-Path -LiteralPath $DrawioExe)) { throw 'Provide -DrawioExe with a draw.io Desktop executable.' }
$reportDrawio = (Resolve-Path -LiteralPath $DrawioExe).Path
$reportSource = Join-Path $reportRoot 'reports/2026-10-17_PIPELINE_CONGTODIEN.drawio'
foreach ($reportPage in @(1, 2)) {
    $reportName = if ($reportPage -eq 1) { 'pipeline' } else { 'attack_pipeline' }
    $reportImage = Join-Path $reportRoot "artifacts/report/$reportName.png"
    $reportProcess = Start-Process -FilePath $reportDrawio -ArgumentList @('--export', '--format', 'png', '--page-index', $reportPage, '--scale', '2', '--border', '12', '--output', "`"$reportImage`"", "`"$reportSource`"") -WindowStyle Hidden -PassThru -RedirectStandardOutput "artifacts/report/$reportName-export.log" -RedirectStandardError "artifacts/report/$reportName-export.err"
    $reportProcess.WaitForExit()
    if ($reportProcess.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $reportImage)) { throw "draw.io export failed for page $reportPage." }
}
$reportSourceMd = if (Test-Path -LiteralPath 'runs/realesrgan_finetune/history_evaluation/summary.json') { 'reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.md' } elseif (Test-Path -LiteralPath 'runs/real_history/summary.json') { 'reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md' } else { 'reports/2026-10-17_REPORT_GUI_THAY_MINH_HOA.md' }
$reportOutput = if (Test-Path -LiteralPath 'runs/realesrgan_finetune/history_evaluation/summary.json') { 'reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.docx' } elseif (Test-Path -LiteralPath 'runs/real_history/summary.json') { 'reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.docx' } elseif (Test-Path -LiteralPath 'runs/real_attacks/summary.json') { 'reports/2026-10-17_REPORT_GUI_THAY_ATTACK_ANH_THAT.docx' } else { 'reports/2026-10-17_REPORT_GUI_THAY_MINH_HOA.docx' }
if (Test-Path -LiteralPath 'runs/quanhui_alignment/summary.json') {
    $reportSourceMd = 'reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.md'
    $reportOutput = 'reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.docx'
}
if (Test-Path -LiteralPath 'runs/history_abstention/summary.json') {
    $reportSourceMd = 'reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.md'
    $reportOutput = 'reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.docx'
}
& $reportPython '-m' 'meterread.reporting.export_teacher_report' '--source' $reportSourceMd '--output' $reportOutput '--pdf'
if ($LASTEXITCODE -ne 0) { throw 'Report export failed.' }
