@echo off
setlocal
cd /d "%~dp0..\.."
"%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:exe /platform:x64 /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll /r:System.Windows.Forms.dll /out:"MOD Magic.exe" packaging\windows\Launcher.cs
exit /b %errorlevel%
