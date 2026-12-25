@echo off
cd /d "%~dp0"
echo === Bifrost Diagnose-Suite (36 Stellungen @ 500 ms + Regressionscheck) ===
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0diagnose\run_diagnose.ps1" %*
echo.
pause
