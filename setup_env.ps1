# Setup the ML/DL/CV learning environment.
# The venv goes on D: because C: is almost full. Change -VenvDir to put it elsewhere.
# Run:  powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
#       powershell -ExecutionPolicy Bypass -File .\setup_env.ps1 -Torch cpu   (no NVIDIA GPU)
param(
    [string]$VenvDir = "D:\ml-env",
    [string]$Torch = "cu126"
)
$ErrorActionPreference = "Stop"

if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating venv at $VenvDir (Python 3.12)..."
    py -3.12 -m venv $VenvDir
}
$py = Join-Path $VenvDir "Scripts\python.exe"

& $py -m pip install --upgrade pip
# PyTorch first, with the CUDA build (RTX 3050 works with CUDA 12.x). About 2.5 GB.
& $py -m pip install --no-cache-dir torch torchvision --index-url "https://download.pytorch.org/whl/$Torch"
& $py -m pip install --no-cache-dir -r "$PSScriptRoot\requirements.txt"
# albumentations pulls opencv-python-headless, which shares the cv2 folder with opencv-python.
# Reinstall the GUI build last so cv2.imshow keeps working.
& $py -m pip install --no-cache-dir --force-reinstall --no-deps opencv-python
# install this repo as a package so notebooks can "import mlkit"
& $py -m pip install -e "$PSScriptRoot"
& $py -m ipykernel install --user --name ml-env --display-name "Python (ml-env)"

Write-Host "`nCheck:"
& $py -c "import torch, cv2, sklearn; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('opencv', cv2.__version__, '| sklearn', sklearn.__version__)"
Write-Host "`nDone. In VSCode: Ctrl+Shift+P > Python: Select Interpreter > $py"
