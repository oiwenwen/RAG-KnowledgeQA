@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python "app.py"
if errorlevel 1 pause
