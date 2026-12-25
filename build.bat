@echo off
cd /d "%~dp0"
echo === Bifrost v0.5.7 One-Click Setup ^& Build ===
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_libs.ps1"
if errorlevel 1 (
    echo.
    echo [FEHLER] setup_libs.ps1 fehlgeschlagen.
    pause
    exit /b 1
)

cmake -B build -DUSE_ONNXRUNTIME=ON -DUSE_DIRECTML=ON -DUSE_SF_NNUE=ON
if errorlevel 1 (
    echo.
    echo [FEHLER] CMake-Konfiguration fehlgeschlagen.
    pause
    exit /b 1
)

cmake --build build --config Release -j
if errorlevel 1 (
    echo.
    echo [FEHLER] Build fehlgeschlagen.
    pause
    exit /b 1
)

echo.
if exist "build\Release\bifrost_regression.exe" (
    "build\Release\bifrost_regression.exe"
) else if exist "build\bifrost_regression.exe" (
    "build\bifrost_regression.exe"
)

echo.
echo === Fertig! bifrost_v0.5.7.exe liegt im build-Ordner. ===
echo === Tipp: run_diagnose.bat starten fuer die 36-Stellungen-Diagnose! ===
pause
