@echo off
REM Video Upscaler - Web Interface Launcher
REM =========================================

echo ============================================
echo    Video Upscaler - Web Interface
echo ============================================
echo.

REM Set Python path for dependencies
set PYTHONPATH=D:\pylibs

REM Change to script directory
cd /d "%~dp0"

echo Starting web server...
echo Open browser at: http://localhost:7860
echo.
echo Press Ctrl+C to stop the server
echo.

python web_app.py

pause
