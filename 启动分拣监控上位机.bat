@echo off
cd /d "%~dp0hmi" || exit /b 1
python -B -X utf8 vivado_line.py --workers 6 --profile fast
if errorlevel 1 pause
