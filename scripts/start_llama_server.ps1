<#
.SYNOPSIS
  Local-first llama.cpp server launcher for Windows:
    1. Auto-downloads prebuilt llama.cpp Windows release into .tools\llama.cpp if missing
    2. Auto-downloads chat LLM (MiniCPM5-2B-Q4_K_M.gguf) + embedding model (nomic-embed-text-v2-moe.Q8_0.gguf) into .\models
    3. Starts dedicated embedding llama-server.exe on EmbedPort (default 9993)
    4. Starts chat LLM llama-server.exe on Port (default 9992) with reasoning disabled by default (--reasoning off)
.EXAMPLE
  .\scripts\start_llama_server.ps1 -Mode cpu
  .\scripts\start_llama_server.ps1 -Mode cuda
  .\scripts\start_llama_server.ps1 -Mode vulkan -Background
#>
param(
    [ValidateSet("cpu", "cuda", "vulkan")]
    [string]$Mode = "cpu",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 9992,
    [int]$EmbedPort = 9993,
    [bool]$StartEmbedding = $true,
    [int]$CtxSize = 0,
    [int]$Parallel = 0,
    [int]$EmbedCtxSize = 0,
    [int]$EmbedParallel = 0,
    [int]$EmbedUbatch = 2048,
    [string]$EmbedPooling = "",
    [ValidateSet("on", "off", "auto")]
    [string]$FlashAttn = "on",
    [ValidateSet("off", "on", "auto")]
    [string]$Reasoning = "off",
    [string]$CacheTypeK = "",
    [string]$CacheTypeV = "",
    [string]$CudaVersion = "13",
    [string]$ModelRepo = "openbmb/MiniCPM5-2B-GGUF",
    [string]$ModelFile = "MiniCPM5-2B-Q4_K_M.gguf",
    [string]$EmbedModelRepo = "mykor/harrier-oss-v1-270m-GGUF",
    [string]$EmbedModelFile = "harrier-oss-v1-270M-Q8_0.gguf",
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ModelDir = Join-Path $ProjectRoot "models"
$LlamaDir = Join-Path $ProjectRoot ".tools\llama.cpp"
$ModeLlamaDir = Join-Path $LlamaDir $Mode
$ModelPath = Join-Path $ModelDir $ModelFile
$EmbedModelPath = Join-Path $ModelDir $EmbedModelFile

function Test-PortRunning([int]$TargetPort) {
    try {
        $resp = Invoke-WebRequest -Uri "http://${HostAddr}:${TargetPort}/health" -TimeoutSec 2 -UseBasicParsing
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Test-BackendMatchesMode([string]$BinPath) {
    $binDir = Split-Path -Parent $BinPath
    if ($Mode -eq "vulkan") {
        return [bool](Get-ChildItem -Path $binDir -Filter "ggml-vulkan*.dll" -ErrorAction SilentlyContinue)
    }
    if ($Mode -eq "cuda") {
        if (-not (Get-ChildItem -Path $binDir -Filter "ggml-cuda*.dll" -ErrorAction SilentlyContinue)) {
            return $false
        }
        $markerPath = Join-Path $ModeLlamaDir ".cuda-version"
        if (Test-Path $markerPath) {
            return ((Get-Content -Path $markerPath -Raw).Trim() -eq $CudaVersion)
        }
        $verDll = Get-ChildItem -Path $ModeLlamaDir -Filter "cudart64_${CudaVersion}*.dll" -Recurse -ErrorAction SilentlyContinue
        if ($verDll) { return $true }
        $anyCudart = Get-ChildItem -Path $ModeLlamaDir -Filter "cudart64_*.dll" -Recurse -ErrorAction SilentlyContinue
        return (-not $anyCudart)
    }
    return $true
}

function Find-LlamaServer {
    foreach ($searchDir in @($ModeLlamaDir, $LlamaDir)) {
        if (Test-Path $searchDir) {
            $candidates = Get-ChildItem -Path $searchDir -Filter "llama-server.exe" -Recurse -ErrorAction SilentlyContinue
            foreach ($cand in $candidates) {
                if (Test-BackendMatchesMode $cand.FullName) { return $cand.FullName }
            }
        }
    }
    $cmd = Get-Command llama-server.exe -ErrorAction SilentlyContinue
    if ($cmd -and ($Mode -eq "cpu" -or (Test-BackendMatchesMode $cmd.Source))) { return $cmd.Source }
    return $null
}

function Ensure-ModelDownloaded([string]$Repo, [string]$FileName, [string]$DestPath) {
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    if (-not (Test-Path $DestPath)) {
        Write-Host "[start_llama_server] Downloading $Repo/$FileName ..."
        $hfUrl = "https://huggingface.co/$Repo/resolve/main/$FileName"
        $partPath = "$DestPath.part"
        if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
            & curl.exe -fL --retry 3 -C - -o $partPath $hfUrl
        } else {
            Invoke-WebRequest -Uri $hfUrl -OutFile $partPath
        }
        Move-Item -Path $partPath -Destination $DestPath -Force
    }
}

$LlmRunning = Test-PortRunning $Port
$EmbedRunning = if ($StartEmbedding) { Test-PortRunning $EmbedPort } else { $true }

if ($LlmRunning) {
    Write-Host "[start_llama_server] Chat LLM llama-server is already running on http://${HostAddr}:${Port}"
}
if ($StartEmbedding -and $EmbedRunning) {
    Write-Host "[start_llama_server] Embedding llama-server is already running on http://${HostAddr}:${EmbedPort}"
}
if ($LlmRunning -and $EmbedRunning) {
    exit 0
}

$LlamaBin = Find-LlamaServer
if (-not $LlamaBin) {
    New-Item -ItemType Directory -Force -Path $ModeLlamaDir | Out-Null
    Write-Host "[start_llama_server] Downloading latest llama.cpp Windows release ($Mode) into $ModeLlamaDir ..."
    $headers = @{ "User-Agent" = "doc-rag-installer"; "Accept" = "application/vnd.github+json" }
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" -Headers $headers
    $chosen = $null
    $cudart = $null
    foreach ($release in $releases) {
        $winAssets = $release.assets | Where-Object { $_.name -like "llama-*" -and $_.name -match "bin-win-" -and $_.name -match "-x64\.zip$" }
        if (-not $winAssets) { continue }
        if ($Mode -eq "cuda") {
            $chosen = $winAssets | Where-Object { $_.name -match "cuda-$([regex]::Escape($CudaVersion))" } | Sort-Object name -Descending | Select-Object -First 1
            if (-not $chosen) {
                $chosen = $winAssets | Where-Object { $_.name -match "-cuda-" } | Sort-Object name -Descending | Select-Object -First 1
            }
            if ($chosen) {
                $suffix = ($chosen.name -split "bin-win-", 2)[1]
                $cudart = $release.assets | Where-Object { $_.name -like "cudart-*" -and $_.name.EndsWith($suffix) } | Select-Object -First 1
            }
        } elseif ($Mode -eq "vulkan") {
            $chosen = $winAssets | Where-Object { $_.name -match "-vulkan-" } | Select-Object -First 1
        } else {
            $chosen = $winAssets | Where-Object { $_.name -match "-cpu-" } | Select-Object -First 1
        }
        if ($chosen) { break }
    }
    if (-not $chosen) {
        throw "Could not locate a Windows x64 ($Mode) llama.cpp release asset."
    }

    if ($Mode -eq "cuda" -and (Test-Path $ModeLlamaDir)) {
        Get-ChildItem -Path $ModeLlamaDir -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
    }
    foreach ($asset in @($chosen, $cudart) | Where-Object { $_ -ne $null }) {
        $zipPath = Join-Path $ModeLlamaDir $asset.name
        Write-Host "[start_llama_server] Downloading $($asset.name) ..."
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath
        Expand-Archive -Path $zipPath -DestinationPath $ModeLlamaDir -Force
        Remove-Item $zipPath -Force
    }
    if ($Mode -eq "cuda") {
        Set-Content -Path (Join-Path $ModeLlamaDir ".cuda-version") -Value $CudaVersion -NoNewline
    }
    $LlamaBin = Find-LlamaServer
    if (-not $LlamaBin) { throw "Failed to locate llama-server.exe after extraction." }
}

if (-not $LlmRunning) {
    Ensure-ModelDownloaded $ModelRepo $ModelFile $ModelPath
}
if ($StartEmbedding -and -not $EmbedRunning) {
    Ensure-ModelDownloaded $EmbedModelRepo $EmbedModelFile $EmbedModelPath
}

$IsGpu = ($Mode -eq "cuda" -or $Mode -eq "vulkan")
$Ngl = if ($IsGpu) { 99 } else { 0 }
$EffectiveParallel = if ($Parallel -gt 0) { $Parallel } elseif ($IsGpu) { 4 } else { 1 }
$EffectiveCtxSize = if ($CtxSize -gt 0) { $CtxSize } elseif ($IsGpu) { 16384 } else { 8192 }
$EffectiveCacheTypeK = if ($CacheTypeK) { $CacheTypeK } elseif ($IsGpu) { "q8_0" } else { "q4_0" }
$EffectiveCacheTypeV = if ($CacheTypeV) { $CacheTypeV } elseif ($IsGpu) { "q8_0" } else { "q4_0" }
$EffectiveEmbedParallel = if ($EmbedParallel -gt 0) { $EmbedParallel } elseif ($IsGpu) { 4 } else { 2 }
$EffectiveEmbedCtxSize = if ($EmbedCtxSize -gt 0) { $EmbedCtxSize } elseif ($IsGpu) { 8192 } else { 4096 }
$EffectiveEmbedPooling = if ($EmbedPooling) {
    $EmbedPooling
} elseif ($EmbedModelFile.ToLower().Contains("harrier") -or $EmbedModelFile.ToLower().Contains("qwen3")) {
    "last"
} elseif ($EmbedModelFile.ToLower().Contains("bge-m3") -or $EmbedModelFile.ToLower().Contains("bge_m3")) {
    "cls"
} else {
    "mean"
}

$EmbedArgsList = @(
    "-m", $EmbedModelPath,
    "--host", $HostAddr,
    "--port", "$EmbedPort",
    "--embedding",
    "--pooling", "$EffectiveEmbedPooling",
    "-c", "$EffectiveEmbedCtxSize",
    "-b", "$EmbedUbatch",
    "-ub", "$EmbedUbatch",
    "-ngl", "$Ngl",
    "-np", "$EffectiveEmbedParallel",
    "-fa", "$FlashAttn"
)

$ArgsList = @(
    "-m", $ModelPath,
    "--host", $HostAddr,
    "--port", "$Port",
    "-c", "$EffectiveCtxSize",
    "-ngl", "$Ngl",
    "-np", "$EffectiveParallel",
    "-fa", "$FlashAttn",
    "-ctk", "$EffectiveCacheTypeK",
    "-ctv", "$EffectiveCacheTypeV",
    "--cache-prompt",
    "--min-p", "0.0",
    "--reasoning", "$Reasoning",
    "--jinja"
)

$EmbedProc = $null
if ($StartEmbedding -and -not $EmbedRunning) {
    Write-Host "[start_llama_server] Starting embedding llama-server ($Mode, $EmbedModelFile, -ngl $Ngl, -np $EffectiveEmbedParallel, -c $EffectiveEmbedCtxSize) on http://${HostAddr}:${EmbedPort} ..."
    $EmbedProc = Start-Process -FilePath $LlamaBin -ArgumentList $EmbedArgsList -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 60; $i++) {
        if (Test-PortRunning $EmbedPort) {
            Write-Host "[start_llama_server] Embedding llama-server ready (PID $($EmbedProc.Id)) at http://${HostAddr}:${EmbedPort}"
            break
        }
        Start-Sleep -Seconds 1
    }
}

if ($LlmRunning) {
    exit 0
}

if ($Background) {
    Write-Host "[start_llama_server] Starting chat LLM llama-server in background ($Mode, $ModelFile, --reasoning $Reasoning, -ngl $Ngl, -np $EffectiveParallel, -fa $FlashAttn, -ctk $EffectiveCacheTypeK, -ctv $EffectiveCacheTypeV) on http://${HostAddr}:${Port} ..."
    Start-Process -FilePath $LlamaBin -ArgumentList $ArgsList -WindowStyle Hidden
} else {
    try {
        Write-Host "[start_llama_server] Starting chat LLM llama-server ($Mode, $ModelFile, --reasoning $Reasoning, -ngl $Ngl, -np $EffectiveParallel, -fa $FlashAttn, -ctk $EffectiveCacheTypeK, -ctv $EffectiveCacheTypeV) on http://${HostAddr}:${Port} ..."
        & $LlamaBin @ArgsList
    } finally {
        if ($EmbedProc -and -not $EmbedProc.HasExited) {
            Write-Host "[start_llama_server] Stopping embedding llama-server (PID $($EmbedProc.Id)) ..."
            Stop-Process -Id $EmbedProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
