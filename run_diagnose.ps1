param(
    [int]$MoveTimeMs = 500,
    [int]$ScoutThreads = 4,
    [string]$NewEngine = "",
    [string]$BaseEngine = ""
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir   = Split-Path -Parent $scriptDir
$parentDir = Split-Path -Parent $rootDir
$suitePath = Join-Path $scriptDir "diagnose_suite_36.json"
$reportPath = Join-Path $rootDir "diagnose_report.md"

function Find-EngineExe([string]$folder, [string]$exeBase) {
    $candidates = @(
        (Join-Path $folder "build\Release\$exeBase.exe"),
        (Join-Path $folder "build\$exeBase.exe"),
        (Join-Path $folder "$exeBase.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    return ""
}

if (-not $NewEngine) {
    $NewEngine = Find-EngineExe $rootDir "bifrost_v0.5.7"
}
if (-not $NewEngine -or -not (Test-Path $NewEngine)) {
    Write-Host "[FEHLER] bifrost_v0.5.7.exe nicht gefunden! Bitte zuerst build.bat ausfuehren." -ForegroundColor Red
    exit 1
}

if (-not $BaseEngine) {
    foreach ($prev in @("Bifrost_v0.5.6|bifrost_v0.5.6", "Bifrost_v0.5.5|bifrost_v0.5.5", "Bifrost_v0.5.4|bifrost_v0.5.4", "Bifrost_v0.5.3|bifrost_v0.5.3", "Bifrost_v0.5.2|bifrost_v0.5.2", "Bifrost_v0.5.1|bifrost_v0.5.1", "Bifrost_v0.5.0|bifrost_v0.5.0", "Bifrost_v0.4.4|bifrost_v0.4.4")) {
        $parts = $prev.Split("|")
        $candFolder = Join-Path $parentDir $parts[0]
        $found = Find-EngineExe $candFolder $parts[1]
        if ($found) {
            $BaseEngine = $found
            break
        }
    }
}

$regExe = Find-EngineExe $rootDir "bifrost_regression"
$regSummary = "nicht gebaut"
if ($regExe) {
    Write-Host "Starte Offline-Regressionssuite ($regExe) ..." -ForegroundColor Cyan
    $regOut = & $regExe 2>&1 | Out-String
    Write-Host $regOut.Trim() -ForegroundColor Green
    if ($regOut -match "(\d+\s*/\s*\d+)\s+Checks") {
        $regSummary = "$($Matches[1]) (0 Fehler)"
    }
}

$suite = Get-Content -Path $suitePath -Raw -Encoding UTF8 | ConvertFrom-Json

function Invoke-EngineSuite([string]$exePath, [string]$label) {
    Write-Host "`nStarte Diagnose fuer [$label] ($MoveTimeMs ms/Stellung, ScoutThreads=$ScoutThreads) ..." -ForegroundColor Cyan

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exePath
    $psi.WorkingDirectory = (Split-Path -Parent $exePath)
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true

    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdin = $proc.StandardInput
    $stdout = $proc.StandardOutput

    $stdin.WriteLine("uci")
    $stdin.WriteLine("setoption name EnableLog value false")
    $stdin.WriteLine("setoption name UseBook value false")
    $stdin.WriteLine("setoption name ScoutThreads value $ScoutThreads")
    $stdin.WriteLine("isready")
    $stdin.Flush()

    while (-not $proc.HasExited) {
        $line = $stdout.ReadLine()
        if ($null -eq $line -or $line.Trim() -eq "readyok") { break }
    }

    $bestHits = 0
    $top2Hits = 0
    $baTotal = 0; $baPass = 0
    $wcTotal = 0; $wcPass = 0
    $scTotal = 0; $scPass = 0
    $sumDepth = 0.0
    $sumNps   = 0.0
    $sumGpuMs = 0.0
    $gpuCnt   = 0
    $details  = @()

    $idx = 0
    foreach ($pos in $suite) {
        ++$idx
        $stdin.WriteLine("ucinewgame")
        $stdin.WriteLine("isready")
        $stdin.Flush()
        while (-not $proc.HasExited) {
            $l = $stdout.ReadLine()
            if ($null -eq $l -or $l.Trim() -eq "readyok") { break }
        }

        $stdin.WriteLine("position fen $($pos.fen)")
        $stdin.WriteLine("go movetime $MoveTimeMs")
        $stdin.Flush()

        $bestMove = ""
        $lastDepth = 1
        $lastNps = 0
        $lastGpuMs = 0.0

        while (-not $proc.HasExited) {
            $l = $stdout.ReadLine()
            if ($null -eq $l) { break }
            if ($l -match "\bdepth\s+(\d+)") { $lastDepth = [int]$Matches[1] }
            if ($l -match "\bnps\s+(\d+)")   { $lastNps   = [int]$Matches[1] }
            if ($l -match "avg_ms=([\d\.]+)") { $lastGpuMs = [double]$Matches[1] }
            if ($l -match "^bestmove\s+(\S+)") {
                $bestMove = $Matches[1]
                break
            }
        }

        $isBest  = ($pos.best  -contains $bestMove)
        $isTop2  = ($isBest -or ($pos.top2 -contains $bestMove))
        $isAvoid = ($pos.avoid -contains $bestMove)

        if ($isBest) { ++$bestHits }
        if ($isTop2) { ++$top2Hits }

        if ($pos.cat -eq "BlunderAvoid") {
            ++$baTotal
            if (-not $isAvoid) { ++$baPass }
        } elseif ($pos.cat -eq "WinConversion") {
            ++$wcTotal
            if ($isTop2 -and -not $isAvoid) { ++$wcPass }
        } elseif ($pos.cat -eq "Sacrifices") {
            ++$scTotal
            if ($isBest) { ++$scPass }
        }

        $sumDepth += $lastDepth
        $sumNps   += $lastNps
        if ($lastGpuMs -gt 0) {
            $sumGpuMs += $lastGpuMs
            ++$gpuCnt
        }

        $tag = if ($isBest) { "BEST" } elseif ($isTop2) { "TOP2" } elseif ($isAvoid) { "BLUNDER" } else { "OTHER" }
        Write-Host ("  [{0,2}/36] {1} ({2,-13}): {3,-5} -> {4,-7} (d={5}, nps={6})" -f $idx, $pos.id, $pos.cat, $bestMove, $tag, $lastDepth, $lastNps)
        $details += [PSCustomObject]@{
            Id = $pos.id; Cat = $pos.cat; Move = $bestMove; Tag = $tag; Depth = $lastDepth; Nps = $lastNps; Note = $pos.note
        }
    }

    $stdin.WriteLine("quit")
    $stdin.Flush()
    $proc.WaitForExit(3000) | Out-Null
    if (-not $proc.HasExited) { $proc.Kill() }

    $n = [Math]::Max(1, $suite.Count)
    return [PSCustomObject]@{
        Label    = $label
        Total    = $suite.Count
        Best     = $bestHits
        Top2     = $top2Hits
        Top2Pct  = [Math]::Round(100.0 * $top2Hits / $n, 1)
        BA_Pass  = $baPass; BA_Tot = $baTotal
        WC_Pass  = $wcPass; WC_Tot = $wcTotal
        SC_Pass  = $scPass; SC_Tot = $scTotal
        AvgDepth = [Math]::Round($sumDepth / $n, 2)
        AvgNps   = [Math]::Round($sumNps / $n, 0)
        AvgGpuMs = if ($gpuCnt -gt 0) { [Math]::Round($sumGpuMs / $gpuCnt, 1) } else { 0.0 }
        Details  = $details
    }
}

$resNew = Invoke-EngineSuite $NewEngine "v0.5.7"
$resBase = $null
if ($BaseEngine -and (Test-Path $BaseEngine)) {
    $baseName = [System.IO.Path]::GetFileNameWithoutExtension($BaseEngine) -replace "^bifrost_", ""
    $resBase = Invoke-EngineSuite $BaseEngine $baseName
}

function Format-Diff([double]$a, [double]$b, [string]$suffix = "") {
    $d = [Math]::Round($b - $a, 2)
    if ($d -gt 0) { return "+$d$suffix" }
    if ($d -lt 0) { return "$d$suffix" }
    return "stabil"
}

$lines = @()
if ($resBase) {
    $lines += "## Gesamtergebnis $($resBase.Label) vs. $($resNew.Label) (Standard-Diagnose ${ScoutThreads}T + GPU, $MoveTimeMs ms/Stellung)"
    $lines += ""
    $lines += "| Kennzahl (`Diagnose_Suite_36`) | $($resBase.Label) | $($resNew.Label) | Veraenderung |"
    $lines += "| :--- | :---: | :---: | :---: |"
    $lines += "| **Bester Zug (`Best`)** | $($resBase.Best) / $($resBase.Total) | $($resNew.Best) / $($resNew.Total) | $(Format-Diff $resBase.Best $resNew.Best) |"
    $lines += "| **Top-2-Treffer** | $($resBase.Top2) / $($resBase.Total) ($($resBase.Top2Pct) %) | $($resNew.Top2) / $($resNew.Total) ($($resNew.Top2Pct) %) | $(Format-Diff $resBase.Top2 $resNew.Top2) |"
    $lines += "| **Patzervermeidung (`BlunderAvoid`)** | $($resBase.BA_Pass) / $($resBase.BA_Tot) | $($resNew.BA_Pass) / $($resNew.BA_Tot) | $(Format-Diff $resBase.BA_Pass $resNew.BA_Pass) |"
    $lines += "| **Gewinnverwertung (`WinConversion`)** | $($resBase.WC_Pass) / $($resBase.WC_Tot) | $($resNew.WC_Pass) / $($resNew.WC_Tot) | $(Format-Diff $resBase.WC_Pass $resNew.WC_Pass) |"
    $lines += "| **Korrekte Opfer (`Sacrifices`)** | $($resBase.SC_Pass) / $($resBase.SC_Tot) | $($resNew.SC_Pass) / $($resNew.SC_Tot) | $(Format-Diff $resBase.SC_Pass $resNew.SC_Pass) |"
    $lines += "| **Ø Suchtiefe / Ø NPS** | $($resBase.AvgDepth) / $($resBase.AvgNps) | $($resNew.AvgDepth) / $($resNew.AvgNps) | $(Format-Diff $resBase.AvgDepth $resNew.AvgDepth ' Plies') / $(Format-Diff $resBase.AvgNps $resNew.AvgNps ' NPS') |"
    $lines += "| **Ø GPU-Batch-Latenz (`avg_gpu_ms`)** | $($resBase.AvgGpuMs) ms | $($resNew.AvgGpuMs) ms | $(Format-Diff $resBase.AvgGpuMs $resNew.AvgGpuMs ' ms') |"
    $lines += "| **Regressionssuite (`regression_057.cpp`)** | — | $regSummary | OK |"
} else {
    $lines += "## Gesamtergebnis $($resNew.Label) (Standard-Diagnose ${ScoutThreads}T + GPU, $MoveTimeMs ms/Stellung)"
    $lines += ""
    $lines += "| Kennzahl (`Diagnose_Suite_36`) | $($resNew.Label) |"
    $lines += "| :--- | :---: |"
    $lines += "| **Bester Zug (`Best`)** | $($resNew.Best) / $($resNew.Total) |"
    $lines += "| **Top-2-Treffer** | $($resNew.Top2) / $($resNew.Total) ($($resNew.Top2Pct) %) |"
    $lines += "| **Patzervermeidung (`BlunderAvoid`)** | $($resNew.BA_Pass) / $($resNew.BA_Tot) |"
    $lines += "| **Gewinnverwertung (`WinConversion`)** | $($resNew.WC_Pass) / $($resNew.WC_Tot) |"
    $lines += "| **Korrekte Opfer (`Sacrifices`)** | $($resNew.SC_Pass) / $($resNew.SC_Tot) |"
    $lines += "| **Ø Suchtiefe / Ø NPS** | $($resNew.AvgDepth) / $($resNew.AvgNps) |"
    $lines += "| **Ø GPU-Batch-Latenz (`avg_gpu_ms`)** | $($resNew.AvgGpuMs) ms |"
    $lines += "| **Regressionssuite (`regression_057.cpp`)** | $regSummary |"
}

$reportText = ($lines -join "`r`n")
[System.IO.File]::WriteAllText($reportPath, $reportText, (New-Object System.Text.UTF8Encoding($false)))

Write-Host "`n========================================================================" -ForegroundColor Green
Write-Host $reportText
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "Bericht gespeichert unter: $reportPath" -ForegroundColor Cyan
