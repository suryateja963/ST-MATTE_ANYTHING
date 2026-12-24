@echo off
REM Checks the install and says how to fix what is wrong. Add --solve for a short test solve.
setlocal
set PY="%~dp0venv\Scripts\python.exe"
%PY% -c "" >nul 2>nul && goto :run
set PY=py -3
%PY% -c "" >nul 2>nul && goto :run
set PY=python
%PY% -c "" >nul 2>nul && goto :run
echo Python was not found. Install Python 3.11 from python.org, then run install_windows.bat.
exit /b 1
:run
%PY% "%~dp0worker\ma2_doctor.py" %*
set CODE=%errorlevel%
if "%~1"=="" echo "%cmdcmdline:"=%" | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b %CODE%
