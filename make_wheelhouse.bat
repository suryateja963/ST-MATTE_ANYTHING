@echo off
REM Builds the folder for "install_windows.bat offline" from this working install.
REM Needs internet and the venv made by install_windows.bat. The folder is several GB; never commit it.
REM   make_wheelhouse.bat [folder]      (default: wheelhouse)
setlocal
cd /d "%~dp0"
set WHEELS=wheelhouse
if not "%~1"=="" set WHEELS=%~1
if not exist venv\Scripts\python.exe (
  echo Run install_windows.bat first: this copies what it installed.
  exit /b 1
)
if not exist MatAnyone2\.git (
  echo MatAnyone2 was not installed by install_windows.bat, so its pinned version is not known.
  exit /b 1
)
if not exist "%WHEELS%" mkdir "%WHEELS%"

echo [1/3] Wheels from requirements.txt...
venv\Scripts\python.exe -m pip download -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 -d "%WHEELS%" || goto :fail

REM A package that only comes as source is built into a wheel now, so the install needs no build step.
for %%F in ("%WHEELS%\*.tar.gz") do (
  venv\Scripts\python.exe -m pip wheel --no-deps -w "%WHEELS%" "%%F" || goto :fail
  del "%%F"
)

echo [2/3] MatAnyone2 source...
git -C MatAnyone2 archive --format=zip -o "%CD%\%WHEELS%\MatAnyone2.zip" HEAD || goto :fail

echo [3/3] Model file...
if exist worker\pretrained_models\matanyone2.pth (
  copy /y worker\pretrained_models\matanyone2.pth "%WHEELS%\matanyone2.pth" >nul
) else (
  echo The model file is not here yet; run the smoke test once to download it, then run this again.
  goto :fail
)

dir /-c "%WHEELS%" | find "File(s)"
echo.
echo Done. Copy this repository and the "%WHEELS%" folder to the other computer, then run:
echo   install_windows.bat offline "%WHEELS%"
goto :eof

:fail
echo Failed - see the message above.
exit /b 1
