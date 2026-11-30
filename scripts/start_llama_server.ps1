<#
.SYNOPSIS
  Local-first llama.cpp server launcher for Windows:
    1. Checks if llama-server is already running on Host:Port (default 127.0.0.1:9092)
    2. Auto-downloads prebuilt llama.cpp Windows release into .tools\llama.cpp if missing
    3. Auto-downloads MiniCPM5 4-bit GGUF into .\models if missing
    4. Starts llama-server.exe on default port 9092
.EXAMPLE
  .\scripts\start_llama_server.ps1 -Mode cpu
  .\scripts\start_llama_server.ps1 -Mode cuda
#>
param(
    [ValidateSet("cpu", "cuda")]
    [string]$Mode = "cpu",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 9092,
    [int]$CtxSize = 8192,
    [string]$ModelRepo = "openbmb/MiniCPM5-2B-GGUF",
    [string]$ModelFile = "MiniCPM5-2B-Q4_K_M.gguf",
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ModelDir = Join-Path $ProjectRoot "models"
$LlamaDir = Join-Path $ProjectRoot ".tools\llama.cpp"
$ModelPath = Join-Path $ModelDir $ModelFile

function Test-LlamaRunning {
    try {
        $resp = Invoke-WebRequest -Uri "http://${HostAddr}:${Port}/health" -TimeoutSec 2 -UseBasicParsing
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Find-LlamaServer {
    if (Test-Path $LlamaDir) {
        $found = Get-ChildItem -Path $LlamaDir -Filter "llama-server.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    $cmd = Get-Command llama-server.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

if (Test-LlamaRunning) {
    Write-Host "[start_llama_server] llama-server is already running on http://${HostAddr}:${Port}"
    exit 0
}

$LlamaBin = Find-LlamaServer
if (-not $LlamaBin) {
    New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
    Write-Host "[start_llama_server] Downloading latest llama.cpp Windows release ($Mode) into $LlamaDir ..."
    $headers = @{ "User-Agent" = "doc-rag-installer"; "Accept" = "application/vnd.github+json" }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest" -Headers $headers
    $winAssets = $release.assets | Where-Object { $_.name -match "win" -and $_.name -match "x64" -and $_.name -like "*.zip" }

    if ($Mode -eq "cuda") {
        $chosen = $winAssets | Where-Object { $_.name -match "cuda" } | Sort-Object name -Descending | Select-Object -First 1
    }
    if (-not $chosen) {
        $chosen = $winAssets | Where-Object { $_.name -match "cpu" } | Select-Object -First 1
    }
    if (-not $chosen) {
        $chosen = $winAssets | Select-Object -First 1
    }
    if (-not $chosen) {
        throw "Could not locate a Windows x64 llama.cpp release asset."
    }

    $zipPath = Join-Path $LlamaDir $chosen.name
    Write-Host "[start_llama_server] Downloading $($chosen.name) ..."
    Invoke-WebRequest -Uri $chosen.browser_download_url -OutFile $zipPath
    Expand-Archive -Path $zipPath -DestinationPath $LlamaDir -Force
    Remove-Item $zipPath -Force
    $LlamaBin = Find-LlamaServer
    if (-not $LlamaBin) { throw "Failed to locate llama-server.exe after extraction." }
}

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
if (-not (Test-Path $ModelPath)) {
    Write-Host "[start_llama_server] Downloading $ModelRepo/$ModelFile ..."
    $hfUrl = "https://huggingface.co/$ModelRepo/resolve/main/$ModelFile"
    $partPath = "$ModelPath.part"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fL --retry 3 -C - -o $partPath $hfUrl
    } else {
        Invoke-WebRequest -Uri $hfUrl -OutFile $partPath
    }
    Move-Item -Path $partPath -Destination $ModelPath -Force
}

$Ngl = if ($Mode -eq "cuda") { 99 } else { 0 }
$ArgsList = @(
    "-m", $ModelPath,
    "--host", $HostAddr,
    "--port", "$Port",
    "-c", "$CtxSize",
    "-ngl", "$Ngl",
    "--min-p", "0.0",
    "--jinja",
    "--embedding"
)

if ($Background) {
    Write-Host "[start_llama_server] Starting llama-server in background ($Mode, -ngl $Ngl) on http://${HostAddr}:${Port} ..."
    Start-Process -FilePath $LlamaBin -ArgumentList $ArgsList -WindowStyle Hidden
} else {
    Write-Host "[start_llama_server] Starting llama-server ($Mode, -ngl $Ngl) on http://${HostAddr}:${Port} ..."
    & $LlamaBin @ArgsList
}
