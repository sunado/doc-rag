@echo off
setlocal enabledelayedexpansion

REM Execute doc-rag CLI using this project's local .venv and local .tools (Windows).
REM Preserves the caller's current working directory once added to PATH.

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "PROJECT_ROOT=%%~fI"

set "VENV_SCRIPTS=%PROJECT_ROOT%\.venv\Scripts"
set "LOCAL_LLAMA_DIR=%PROJECT_ROOT%\.tools\llama.cpp"

REM Avoid PaddlePaddle 3.3.x PIR/oneDNN CPU crash
if not defined PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT set "PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0"
if not defined FLAGS_use_mkldnn set "FLAGS_use_mkldnn=0"

if exist "%LOCAL_LLAMA_DIR%" (
    for /r "%LOCAL_LLAMA_DIR%" %%F in (llama-server.exe) do (
        set "PATH=%%~dpF;!PATH!"
        goto :run_cli
    )
)

:run_cli
if exist "%VENV_SCRIPTS%\doc-rag.exe" (
    "%VENV_SCRIPTS%\doc-rag.exe" %*
    exit /b %ERRORLEVEL%
)
if exist "%VENV_SCRIPTS%\python.exe" (
    "%VENV_SCRIPTS%\python.exe" -m doc_rag %*
    exit /b %ERRORLEVEL%
)

echo Error: Local virtual environment not found at "%PROJECT_ROOT%\.venv" 1>&2
echo Run setup first using uv: uv venv ^&^& uv pip install -e . 1>&2
exit /b 1
