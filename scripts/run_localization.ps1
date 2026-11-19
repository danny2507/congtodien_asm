param([switch]$SkipRecognizer, [switch]$SecondRound)
# Full-frame pipeline: weakly supervised strip localization + real-domain recognizer.
# Requires .venv (see README) and a GPU is recommended.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$py = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw 'Create .venv first (see README)' }
function Run { & $py -W ignore @args; if ($LASTEXITCODE -ne 0) { throw "Failed: $args" } }

# Data: 1,070 Quanhui full frames (filename readings) + dbortnik glyphs for the base recognizer.
Run -m meterread.preparation.download_datasets
Run -m meterread.preparation.download_extra_datasets
Run -m meterread.preparation.prepare_extra

if (-not $SkipRecognizer) {
    Run -m meterread.training.pilot --config configs/pilot.json --output runs/pilot --stages recognizer
    Run -m meterread.training.recognizer --manifest data/processed/extra_dbortnik/manifest.csv --output runs/extended_recognizer_v2 --epochs 8 --synthetic-train 4096 --synthetic-val 256 --seed 142
}

# Round 1: pseudo-boxes from the synthetic/glyph recognizer.
Run -m meterread.localization.pseudo_label --recognizer runs/extended_recognizer_v2/recognizer.pt --output runs/localization/pseudo_boxes.json
Run -m meterread.training.localizer --pseudo runs/localization/pseudo_boxes.json --output runs/localization --min-mean-logp -0.6931
Run -m meterread.training.real_recognizer --pseudo runs/localization/pseudo_boxes.json --localizer runs/localization/localizer.pt --output runs/real_recognizer --min-mean-logp -0.6931
Run -m meterread.evaluation.localization --localizer runs/localization/localizer.pt --pseudo runs/localization/pseudo_boxes.json --output runs/localization/evaluation.json --recognizer synthetic=runs/extended_recognizer_v2/recognizer.pt --recognizer real=runs/real_recognizer/recognizer.pt
Run -m meterread.reporting.localization_figures --evaluation runs/localization/evaluation.json

if ($SecondRound) {
    # Round 2: pseudo-boxes re-estimated with the adapted recognizer.
    Run -m meterread.localization.pseudo_label --recognizer runs/real_recognizer/recognizer.pt --output runs/localization_r2/pseudo_boxes.json
    Run -m meterread.training.localizer --pseudo runs/localization_r2/pseudo_boxes.json --output runs/localization_r2 --min-mean-logp -0.6931
    Run -m meterread.training.real_recognizer --pseudo runs/localization_r2/pseudo_boxes.json --localizer runs/localization_r2/localizer.pt --output runs/real_recognizer_r2 --min-mean-logp -0.6931
    Run -m meterread.evaluation.localization --localizer runs/localization_r2/localizer.pt --pseudo runs/localization_r2/pseudo_boxes.json --output runs/localization_r2/evaluation.json --recognizer synthetic=runs/extended_recognizer_v2/recognizer.pt --recognizer real=runs/real_recognizer_r2/recognizer.pt
    Run -m meterread.reporting.localization_figures --evaluation runs/localization_r2/evaluation.json
    # Confidence calibration for the full-frame reader API (val split).
    Run -m meterread.training.calibrate_full_frame
    # Classical HOG/template recognizer on the same boxes (needs scikit-learn: pip install -e ".[classical]").
    Run -m meterread.evaluation.classical_reader
    Run -m meterread.reporting.classical_figures
}
Write-Output 'Completed: runs/localization/evaluation.json'
