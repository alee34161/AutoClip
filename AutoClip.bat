@echo off
rem Double-click to open the auto-clipper window (uses the project's .venv, no terminal).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo .venv not found. Follow the Setup steps in README.md first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m autoclip.gui
