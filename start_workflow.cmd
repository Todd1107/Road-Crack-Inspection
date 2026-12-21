@echo off
setlocal
cd /d "%~dp0"
python workflow_gui.py
if errorlevel 1 pause
