@echo off
REM MatAnyone2 worker environment for the Nuke plugin (Windows, NVIDIA RTX 50 series)
REM Run from the project folder. Needs: Python 3.11 (py launcher) and Git on PATH.
REM
REM   install_windows.bat                    install from the internet
REM   install_windows.bat offline [folder]   install from a wheelhouse folder only (default: wheelhouse)
REM                                          made by make_wheelhouse.bat; needs no internet or Git
setlocal
cd /d "%~dp0"
set OFFLINE=0
set WHEELS=wheelhouse
if /i "%~1"=="offline" set OFFLINE=1
if not "%~2"=="" set WHEELS=%~2
if "%OFFLINE%"=="1" if not exist "%WHEELS%\MatAnyone2.zip" (
  echo Offline install: "%WHEELS%\MatAnyone2.zip" not found. Build the folder first with make_wheelhouse.bat.
  exit /b 1
)

echo [1/5] Creating venv...
REM Run again to update or repair: a venv that works is kept (uv refuses to make one over it)
if exist venv\Scripts\python.exe venv\Scripts\python.exe -c "" 2>nul && goto :venv_ready
REM Falls back to uv when python.org 3.11 is not registered with the py launcher
py -3.11 -m venv venv 2>nul || uv venv --seed --managed-python --python 3.11 venv || goto :fail
:venv_ready
call venv\Scripts\activate.bat
if "%OFFLINE%"=="0" python -m pip install --upgrade pip

echo [2/5] PyTorch with CUDA 12.8 (needed for RTX 50 / Blackwell)...
if "%OFFLINE%"=="1" (
  pip install --no-index --find-links "%WHEELS%" torch==2.11.0 torchvision==0.26.0 || goto :fail
) else (
  pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || goto :fail
)

echo [3/5] MatAnyone2 source (pinned commit)...
set MA2_COMMIT=0079197acd6d16a741f71558809c06c586c579e0
if "%OFFLINE%"=="1" if not exist MatAnyone2 (
  python -c "import sys,zipfile;zipfile.ZipFile(sys.argv[1]).extractall('MatAnyone2')" "%WHEELS%\MatAnyone2.zip" || goto :fail
)
if not exist MatAnyone2 (
  git init -q MatAnyone2 || goto :fail
  git -C MatAnyone2 fetch -q --depth 1 https://github.com/pq-yang/MatAnyone2.git %MA2_COMMIT% || goto :fail
  git -C MatAnyone2 checkout -q FETCH_HEAD || goto :fail
)

echo [4/5] Inference-only dependencies, at the tested versions...
if "%OFFLINE%"=="1" (
  pip install --no-index --find-links "%WHEELS%" -r requirements.txt || goto :fail
  REM what "pip install -e" does, without needing its build tool downloaded
  python -c "import os,site;open(os.path.join(site.getsitepackages()[0],'matanyone2_source.pth'),'w').write(os.path.abspath('MatAnyone2'))" || goto :fail
  if exist "%WHEELS%\matanyone2.pth" (
    if not exist worker\pretrained_models mkdir worker\pretrained_models
    copy /y "%WHEELS%\matanyone2.pth" worker\pretrained_models\matanyone2.pth >nul
  )
) else (
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 || goto :fail
  pip install -e MatAnyone2 --no-deps || goto :fail
)

echo [5/5] Checking the GPU...
python -c "import torch;print('CUDA:',torch.cuda.is_available(),'|',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"

echo.
echo Done. The Nuke node finds this venv by itself.
echo To check everything, run: check_install.bat --solve
goto :eof

:fail
echo Install failed - see the message above.
exit /b 1
