@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment .venv not found in "%~dp0".
    echo Run in PowerShell: python -m venv .venv ^&^& .\.venv\Scripts\python.exe -m pip install -e ".[hybrid,web]"
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m rag1 web --open %*
if errorlevel 1 (
    echo.
    echo RAG-1 web server exited with an error.
    pause
    exit /b 1
)
