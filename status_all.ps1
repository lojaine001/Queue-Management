<#
.SYNOPSIS
    Displays comprehensive health and status of all IQMS components.
#>

$ErrorActionPreference = "SilentlyContinue"
$rootDir = $PSScriptRoot
if (-not $rootDir) { $rootDir = Get-Location }

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "              IQMS SYSTEM STATUS OVERVIEW                 " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. PostgreSQL
$pg = Get-Service -Name *postgres* -ErrorAction SilentlyContinue | Select-Object -First 1
if ($pg -and $pg.Status -eq "Running") {
    Write-Host "[OK] Database:      PostgreSQL is Running ($($pg.Name))" -ForegroundColor Green
} else {
    Write-Host "[!] Database:      PostgreSQL service is NOT running!" -ForegroundColor Red
}

# 2. Ports Check
function Check-Port($name, $port, $url) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) {
        Write-Host "[OK] $name`:".PadRight(20) "Port $port [Listening] (PID: $($conn.OwningProcess)) -> $url" -ForegroundColor Green
    } else {
        Write-Host "[-] $name`:".PadRight(20) "Port $port [Offline]" -ForegroundColor Red
    }
}

Check-Port "FastAPI Backend" 8000 "http://localhost:8000/health"
Check-Port "Streamlit Dashboard" 8501 "http://localhost:8501"
Check-Port "IQMS-Web Frontend" 3001 "http://localhost:3001"

# ngrok tunnel (public URL for IQMS-Web; /api is proxied through it to 8000)
try {
    $tunnel = (Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 2).tunnels |
        Where-Object { $_.config.addr -match ":3001$" } | Select-Object -First 1
} catch { $tunnel = $null }
if ($tunnel) {
    Write-Host "[OK] ngrok Tunnel:".PadRight(20) "$($tunnel.public_url) -> localhost:3001" -ForegroundColor Green
} else {
    Write-Host "[-] ngrok Tunnel:".PadRight(20) "Offline" -ForegroundColor Red
}

# 3. Auto-Predict Scheduler Status
$schedJson = Join-Path $rootDir ".runtime\scheduler.json"
if (Test-Path $schedJson) {
    try {
        $sched = Get-Content $schedJson -Raw | ConvertFrom-Json
        $hb = [datetime]::Parse($sched.heartbeat)
        $diffSec = ([datetime]::UtcNow - $hb.ToUniversalTime()).TotalSeconds
        if ($diffSec -lt 120 -and (Get-Process -Id $sched.pid -ErrorAction SilentlyContinue)) {
            Write-Host "[OK] ML Scheduler:       Running (PID: $($sched.pid), Heartbeat: $([math]::Round($diffSec))s ago)" -ForegroundColor Green
        } else {
            Write-Host "[!] ML Scheduler:       Stale or inactive (Heartbeat: $([math]::Round($diffSec))s ago)" -ForegroundColor Yellow
        }
    } catch {
        Write-Host "[-] ML Scheduler:       Could not read status" -ForegroundColor Yellow
    }
} else {
    Write-Host "[-] ML Scheduler:       No runtime heartbeat found" -ForegroundColor Red
}

# 4. Camera Pipelines (and the Web Push alert checker)
$pyProcs = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" -ErrorAction SilentlyContinue
$pushProcs = @($pyProcs | Where-Object { $_.CommandLine -match "push_alert_checker\.py" -and $_.CommandLine -match "venv" })
if ($pushProcs.Count -eq 1) {
    Write-Host "[OK] Push Alerts:       Running (PID: $($pushProcs[0].ProcessId))" -ForegroundColor Green
} elseif ($pushProcs.Count -gt 1) {
    Write-Host "[!] Push Alerts:       $($pushProcs.Count) copies running - phones get duplicate alerts (run stop_all/start_all)" -ForegroundColor Yellow
} else {
    Write-Host "[-] Push Alerts:       Offline" -ForegroundColor Red
}
$pipeA = $pyProcs | Where-Object { $_.CommandLine -match "Head-Detector" -and $_.CommandLine -match "main.py" } | Select-Object -First 1
$pipeB = $pyProcs | Where-Object { $_.CommandLine -match "queue_management_v2.py" } | Select-Object -First 1

if ($pipeA) {
    Write-Host "[OK] Pipeline A (Exit):  Running (PID: $($pipeA.ProcessId), Camera: Bosch_Camera_exit)" -ForegroundColor Green
} else {
    Write-Host "[-] Pipeline A (Exit):  Offline" -ForegroundColor Red
}

if ($pipeB) {
    Write-Host "[OK] Pipeline B (Enter): Running (PID: $($pipeB.ProcessId), Camera: Bosch_Camera_Entrance)" -ForegroundColor Green
} else {
    Write-Host "[-] Pipeline B (Enter): Offline" -ForegroundColor Red
}

# Last regression check (tools\regression_test.ps1; runs daily via Task Scheduler)
$regFile = Join-Path $rootDir "logs\regression_latest.txt"
if (Test-Path $regFile) {
    $reg = (Get-Content $regFile -Raw).Trim().Split("|")
    $regColor = if ([int]$reg[3] -gt 0) { "Red" } elseif ([int]$reg[2] -gt 0) { "Yellow" } else { "Green" }
    $regTag = if ([int]$reg[3] -gt 0) { "[!]" } else { "[OK]" }
    Write-Host "$regTag Regression:    $($reg[0]) - $($reg[1]) pass, $($reg[2]) warn, $($reg[3]) fail" -ForegroundColor $regColor
} else {
    Write-Host "[-] Regression:    never run (tools\regression_test.ps1)" -ForegroundColor Yellow
}

# 5. RTSP Camera Ping
Write-Host "`n--- Physical Camera Network Check ---" -ForegroundColor Cyan
# Addresses come from each camera's config.yml (ip_address: 'host:port/...'), so they
# stay right when a camera moves.
$cams = @()
foreach ($cfg in @(
    @{ Name = "Entrance";   Path = "Queue-Management-System-v2-main\Queue-Management-System-v2-main\config.yml" },
    @{ Name = "Exit/Lanes"; Path = "Head-Detector\config.yml" }
)) {
    $cfgPath = Join-Path $rootDir $cfg.Path
    $line = Get-Content $cfgPath -ErrorAction SilentlyContinue | Where-Object { $_ -match "^\s*ip_address\s*:" } | Select-Object -First 1
    if ($line -match "ip_address\s*:\s*['""]?(?:[a-z]+://)?(?:[^@/'""]+@)?([^:/'""\s]+)(?::(\d+))?") {
        $port = if ($Matches[2]) { [int]$Matches[2] } else { 554 }
        $cams += @{ Name = "$($cfg.Name) ($($Matches[1]):$port)"; IP = $Matches[1]; Port = $port }
    } else {
        Write-Host "[!] $($cfg.Name): no ip_address in $($cfg.Path)" -ForegroundColor Yellow
    }
}
foreach ($c in $cams) {
    $t = Test-NetConnection -ComputerName $c.IP -Port $c.Port -WarningAction SilentlyContinue
    if ($t.TcpTestSucceeded) {
        Write-Host "[OK] $($c.Name) reachable" -ForegroundColor Green
    } else {
        Write-Host "[!] $($c.Name) NOT REACHABLE" -ForegroundColor Yellow
    }
}

Write-Host "==========================================================" -ForegroundColor Cyan
