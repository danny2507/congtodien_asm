$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'
}
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    uv venv --python 3.11 .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
}
# CUDA 11.8 supports the installed NVIDIA 527.99 driver on this laptop.
uv pip install --python .venv/Scripts/python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
uv pip install --python .venv/Scripts/python.exe -e '.[dev,ocr]'
if ($LASTEXITCODE -ne 0) { throw 'Project installation failed' }
& .venv/Scripts/python.exe -c "import torch; print('PyTorch', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch verification failed' }
