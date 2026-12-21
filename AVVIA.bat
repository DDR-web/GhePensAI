@echo off
setlocal
cd /d "%~dp0"
if exist ".windows\active.json" (
  py -3.12 -m ghepensai.windows_start %*
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m ghepensai studio %*
) else (
  echo Esegui prima INSTALLA.bat
  pause
  exit /b 1
)
if errorlevel 1 (
  pause
  exit /b 1
)
