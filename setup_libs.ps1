$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ParentRoot  = Split-Path -Parent $ProjectRoot
$OrtRoot     = Join-Path $ProjectRoot "libs\onnxruntime-dml"
$IncludeDir  = Join-Path $OrtRoot "include"
$LibDir      = Join-Path $OrtRoot "lib"
$SfRoot      = Join-Path $ProjectRoot "libs\stockfish-nnue"
$TempDir     = Join-Path $ProjectRoot "libs\_tmp_setup"
$SfCommit    = "f21610e51a436b69fabdcc89d8fe25ff0c2d5731"

Write-Host "=== Bifrost v0.5.7 Setup: DirectML + Official Stockfish NNUE + Syzygy ===" -ForegroundColor Cyan

New-Item -ItemType Directory -Force -Path $IncludeDir | Out-Null
New-Item -ItemType Directory -Force -Path $LibDir     | Out-Null
New-Item -ItemType Directory -Force -Path $TempDir    | Out-Null

# 1. Reuse ONNX Runtime DirectML from sibling Bifrost_v0.3.2, Bifrost_v0.3.1, Bifrost_v0.3.0, Bifrost_v0.2, or Bifrost_v0.1
foreach ($sib in @("Bifrost_v0.5.6", "Bifrost_v0.5.5", "Bifrost_v0.5.4", "Bifrost_v0.5.3", "Bifrost_v0.5.2", "Bifrost_v0.5.1", "Bifrost_v0.5.0", "Bifrost_v0.4.4", "Bifrost_v0.4.3", "Bifrost_v0.4.2", "Bifrost_v0.4.1", "Bifrost_v0.4.0", "Bifrost_v0.3.5", "Bifrost_v0.3.4", "Bifrost_v0.3.3", "Bifrost_v0.3.2", "Bifrost_v0.3.1", "Bifrost_v0.3.0", "Bifrost_v0.2", "Bifrost_v0.1")) {
    $SibOrt = Join-Path $ParentRoot "$sib\libs\onnxruntime-dml"
    if (-not (Test-Path (Join-Path $IncludeDir "onnxruntime_cxx_api.h")) -and (Test-Path (Join-Path $SibOrt "include\onnxruntime_cxx_api.h"))) {
        Write-Host "[1/3] Kopiere vorhandene ONNX Runtime DirectML Libs aus $sib..." -ForegroundColor Green
        Copy-Item -Path (Join-Path $SibOrt "include\*") -Destination $IncludeDir -Recurse -Force
        Copy-Item -Path (Join-Path $SibOrt "lib\*")     -Destination $LibDir     -Recurse -Force
        break
    }
}

if (-not (Test-Path (Join-Path $IncludeDir "onnxruntime_cxx_api.h"))) {
    $OrtZip = Join-Path $TempDir "ort_dml.zip"
    Write-Host "[1/3] Lade Microsoft.ML.OnnxRuntime.DirectML von NuGet..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML" -OutFile $OrtZip
    $OrtExtract = Join-Path $TempDir "ort_extracted"
    Expand-Archive -Path $OrtZip -DestinationPath $OrtExtract -Force
    Copy-Item -Path (Join-Path $OrtExtract "build\native\include\*") -Destination $IncludeDir -Recurse -Force
    Copy-Item -Path (Join-Path $OrtExtract "runtimes\win-x64\native\*") -Destination $LibDir -Force
} else {
    Write-Host "[1/3] ONNX Runtime DirectML bereits vorhanden." -ForegroundColor Green
}

if (-not (Test-Path (Join-Path $LibDir "DirectML.dll"))) {
    $DmlZip = Join-Path $TempDir "dml.zip"
    Write-Host "[2/3] Lade Microsoft.AI.DirectML von NuGet..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML" -OutFile $DmlZip
    $DmlExtract = Join-Path $TempDir "dml_extracted"
    Expand-Archive -Path $DmlZip -DestinationPath $DmlExtract -Force
    if (Test-Path (Join-Path $DmlExtract "include")) {
        Copy-Item -Path (Join-Path $DmlExtract "include\*") -Destination $IncludeDir -Recurse -Force
    }
    if (Test-Path (Join-Path $DmlExtract "bin\x64-win")) {
        Copy-Item -Path (Join-Path $DmlExtract "bin\x64-win\*.dll") -Destination $LibDir -Force
        Copy-Item -Path (Join-Path $DmlExtract "bin\x64-win\*.lib") -Destination $LibDir -Force -ErrorAction SilentlyContinue
    }
} else {
    Write-Host "[2/3] DirectML.dll bereits vorhanden." -ForegroundColor Green
}

# 3. Reuse Stockfish NNUE + Syzygy from sibling Bifrost_v0.3.2, Bifrost_v0.3.1, Bifrost_v0.3.0, or Bifrost_v0.2
foreach ($sib in @("Bifrost_v0.5.6", "Bifrost_v0.5.5", "Bifrost_v0.5.4", "Bifrost_v0.5.3", "Bifrost_v0.5.2", "Bifrost_v0.5.1", "Bifrost_v0.5.0", "Bifrost_v0.4.4", "Bifrost_v0.4.3", "Bifrost_v0.4.2", "Bifrost_v0.4.1", "Bifrost_v0.4.0", "Bifrost_v0.3.5", "Bifrost_v0.3.4", "Bifrost_v0.3.3", "Bifrost_v0.3.2", "Bifrost_v0.3.1", "Bifrost_v0.3.0", "Bifrost_v0.2")) {
    $SibSf = Join-Path $ParentRoot "$sib\libs\stockfish-nnue\src"
    if (-not (Test-Path (Join-Path $SfRoot "src\nnue\network.cpp")) -and (Test-Path (Join-Path $SibSf "nnue\network.cpp"))) {
        Write-Host "[3/3] Kopiere vorhandenen Stockfish NNUE-Kern aus $sib..." -ForegroundColor Green
        New-Item -ItemType Directory -Force -Path $SfRoot | Out-Null
        Copy-Item -Path $SibSf -Destination $SfRoot -Recurse -Force
        break
    }
}

if (-not (Test-Path (Join-Path $SfRoot "src\nnue\network.cpp"))) {
    $SfZip = Join-Path $TempDir "sf_nnue.zip"
    Write-Host "[3/3] Lade offiziellen Stockfish NNUE-Kern (Commit $($SfCommit.Substring(0,8)))..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://github.com/official-stockfish/Stockfish/archive/$SfCommit.zip" -OutFile $SfZip
    $SfExtract = Join-Path $TempDir "sf_extracted"
    Expand-Archive -Path $SfZip -DestinationPath $SfExtract -Force
    New-Item -ItemType Directory -Force -Path $SfRoot | Out-Null
    Copy-Item -Path (Join-Path $SfExtract "Stockfish-$SfCommit\src") -Destination $SfRoot -Recurse -Force
} else {
    Write-Host "[3/3] Offizieller Stockfish NNUE-Kern bereits vorhanden." -ForegroundColor Green
}

Remove-Item -Recurse -Force $TempDir

Write-Host "`nFertig! Jetzt kompilieren:" -ForegroundColor Green
Write-Host "  cmake -B build -DUSE_ONNXRUNTIME=ON -DUSE_DIRECTML=ON -DUSE_SF_NNUE=ON" -ForegroundColor Cyan
Write-Host "  cmake --build build --config Release" -ForegroundColor Cyan
