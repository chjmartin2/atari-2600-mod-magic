@echo off
setlocal
set "ROM=%~f1"
cd /d "%~dp0"
if defined ROM (
    python -m modmagic.stella_play "%ROM%"
) else (
    python -m modmagic.stella_play
)
if errorlevel 1 pause
