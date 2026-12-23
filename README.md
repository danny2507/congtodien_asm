# Mechanical Meter Reading from Images

## Overview

The project locates the digit window in a meter photograph, rectifies the crop, and reads the digits with a CNN–BiLSTM recognizer. It returns the reading, confidence, and a review status. Leading zeros are preserved.

The code also includes experiments with super-resolution (SR), multi-frame fusion, reading-history priors, and classical recognition baselines. Most real photographs are water meters; reading histories used in the experiments are simulated.

## How to Run

Run the commands below from the project root in PowerShell, using Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

### Installation

For CPU:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -e ".[dev,classical]"
```

For an NVIDIA GPU supporting CUDA 11.8, use this setup script instead:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

### Training and Evaluation

Image datasets and trained checkpoints are not included in Git. The following command downloads the data, trains the localizer and recognizer for two rounds, calibrates confidence, and evaluates the classical baselines. A GPU is recommended for this step.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_localization.ps1 -SecondRound
```

The final checkpoints are saved to `runs/localization_r2/localizer.pt` and `runs/real_recognizer_r2/recognizer.pt`. Evaluation results are written to `runs/localization_r2/evaluation.json`.

### Reading an Image

Once the checkpoints are available, replace `photo.jpg` with the path to your image:

```powershell
.venv/Scripts/python.exe examples/read_full_frame.py "photo.jpg" --n-digits 5 --save-vis output.png
```

Use `--n-digits 6` for a six-wheel meter. The program prints the result as JSON and saves an image with the detected digit window to `output.png`.

Other commands:

```powershell
# Run a small training and evaluation pipeline on simulated data
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Profile smoke

# Run the SR/OCR experiments
powershell -ExecutionPolicy Bypass -File scripts/run_sr_experiments.ps1

# Test the core code without trained checkpoints
.venv/Scripts/python.exe -m pytest -q
```

EasyOCR and CatBoost are only needed for their respective experiment branches. Install them with `uv pip install --python .venv/Scripts/python.exe -e ".[ocr,gate-search]"`.

## Directory Structure

```text
configs/                 Training and experiment configurations
examples/                Image-reading and dataloader examples
scripts/                 Setup, training, and evaluation scripts
src/meterread/
    analysis/            History-error analysis and gate model selection
    classical/           Classical recognition baselines
    datasets/            Datasets, splits, and dataloaders
    degrade/, synth/     Image generation and simulated degradation
    localization/        Digit-window detection and rectification
    models/              OCR and SR architectures
    methods/, inference/ Reading pipelines and prediction fusion
    history/             Reading-history priors and gate models
    preprocessing/       Image normalization and alignment
    training/            Training and confidence calibration
    evaluation/          Model evaluation
    cli.py, workflows.py Terminal and Python entry points
data/                    Dataset metadata, model sources, and licenses
                         Downloaded/processed images are generated locally, not tracked
tests/                   Core data, localization, recognition, fusion, and metric tests
runs/                    Checkpoints and run outputs, not tracked
pyproject.toml           Dependencies and package configuration
```
