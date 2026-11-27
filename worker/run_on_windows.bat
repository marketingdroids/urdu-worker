@echo off
REM Runs the worker on your Windows PC. Keep this window open; it checks for new videos every minute.
REM First time only: install Python 3.12+ (tick "Add to PATH") and run:  winget install Gyan.FFmpeg
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python worker.py
pause
