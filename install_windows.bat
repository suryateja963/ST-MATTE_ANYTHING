@echo off
REM MatAnyone2 worker environment for the Nuke plugin (Windows, NVIDIA RTX 50 series)
REM Run from the project folder. Needs: Python 3.11 (py launcher) and Git on PATH.
setlocal
cd /d "%~dp0"

echo [1/5] Creating venv...
REM Falls back to uv when python.org 3.11 is not registered with the py launcher
py -3.11 -m venv venv 2>nul || uv venv --seed --managed-python --python 3.11 venv || goto :fail
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo [2/5] PyTorch with CUDA 12.8 (needed for RTX 50 / Blackwell)...
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || goto :fail

echo [3/5] MatAnyone2 source (pinned commit)...
set MA2_COMMIT=0079197acd6d16a741f71558809c06c586c579e0
if not exist MatAnyone2 (
  git init -q MatAnyone2 || goto :fail
  git -C MatAnyone2 fetch -q --depth 1 https://github.com/pq-yang/MatAnyone2.git %MA2_COMMIT% || goto :fail
  git -C MatAnyone2 checkout -q FETCH_HEAD || goto :fail
)

echo [4/5] Inference-only dependencies, at the tested versions...
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 || goto :fail
pip install -e MatAnyone2 --no-deps || goto :fail

echo [5/5] Checking the GPU...
python -c "import torch;print('CUDA:',torch.cuda.is_available(),'|',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"

echo.
echo Done. The Nuke node finds this venv by itself.
goto :eof

:fail
echo Install failed - see the message above.
exit /b 1
