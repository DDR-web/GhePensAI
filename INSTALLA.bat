@echo off
setlocal
cd /d "%~dp0"
py -3.12 -V >nul 2>&1
if errorlevel 1 (
  echo Installa Python 3.12 x64 con il launcher py da https://www.python.org/downloads/windows/
  pause
  exit /b 1
)
py -3.12 -u -m ghepensai.windows_setup %*
set "rc=%errorlevel%"
pause
exit /b %rc%
