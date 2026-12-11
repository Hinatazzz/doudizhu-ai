@echo off
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" advisor_gui.py
) else (
    python advisor_gui.py
)
pause
