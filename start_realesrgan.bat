@echo off
echo ================================================
echo Video Upscaler - Real-ESRGAN (Python 3.10)
echo ================================================
echo.
echo Starting web interface...
echo.
call "%~dp0venv310\Scripts\activate.bat"
python "%~dp0web_app.py"
pause
