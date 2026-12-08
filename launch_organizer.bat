@echo off
title Local AI File Organizer (Offline)
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
start "" "http://127.0.0.1:8501"
.\.venv\Scripts\python.exe -m app.web_ui
pause
