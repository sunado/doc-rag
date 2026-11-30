@echo off
REM Convenience top-level Windows launcher so adding the repository root to PATH lets you call `doc_rag` directly.
call "%~dp0scripts\doc_rag.bat" %*
exit /b %ERRORLEVEL%
