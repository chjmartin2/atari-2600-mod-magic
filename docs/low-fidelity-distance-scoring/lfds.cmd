@echo off
setlocal
if exist "%~dp0runtime\python.exe" (
    "%~dp0runtime\python.exe" -B "%~dp0scripts\compare_pcm.py" --format text %*
) else (
    python -B "%~dp0scripts\compare_pcm.py" --format text %*
)
exit /b %errorlevel%
