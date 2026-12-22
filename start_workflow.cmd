@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" workflow_gui.py
) else (
    python workflow_gui.py
)
if errorlevel 1 pause
