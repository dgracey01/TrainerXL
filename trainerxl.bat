@echo off
title TrainerXL
cd /d "%~dp0"

REM ── Per-run log: logs\log_MM-DD-YYYY-HH-MM.log (24-hour time) ──
if not exist "logs" mkdir "logs"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format MM-dd-yyyy-HH-mm"') do set "TS=%%i"
set "LOG=logs\log_%TS%.log"
echo ==== TrainerXL run %TS% ====> "%LOG%"
echo [TrainerXL] logging to "%LOG%"

REM ── First run: create the venv + hardware-aware environment (CUDA / ROCm / CPU) ──
if not exist ".venv\Scripts\python.exe" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python 3.10+ was not found on PATH. Install it and re-run.
        echo [ERROR] Python 3.10+ was not found on PATH.>> "%LOG%"
        pause
        exit /b 1
    )
    echo [TrainerXL] First run: creating venv and detecting GPU backend ^(CUDA / ROCm / CPU^)...
    python -m venv .venv
    ".venv\Scripts\python.exe" setup_env.py 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG%' -Append"
)

if exist "web\.restart" del /q "web\.restart"

:run
echo [TrainerXL] Launching web app.
echo            On this PC:        http://localhost:7860
echo            From the network:  http://%COMPUTERNAME%:7860
echo [TrainerXL] Launching web app  ^(localhost:7860 / %COMPUTERNAME%:7860^)>> "%LOG%"
".venv\Scripts\python.exe" web\app.py 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG%' -Append"
if exist "web\.restart" (
    del /q "web\.restart"
    echo [TrainerXL] Restart requested - relaunching...
    goto run
)
pause
