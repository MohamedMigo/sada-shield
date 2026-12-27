@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Follow the Python setup in README.md before running this demo.
    exit /b 1
)
".venv\Scripts\python.exe" -u scripts\launch_submission.py %*
exit /b %errorlevel%
