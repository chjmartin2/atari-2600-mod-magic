@echo off
cd /d "%~dp0"
python -m modmagic.gui %*
if errorlevel 1 pause
