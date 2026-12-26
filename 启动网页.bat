@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "NO_PROXY=127.0.0.1,localhost,::1,%NO_PROXY%"
python "app.py"
if errorlevel 1 pause
