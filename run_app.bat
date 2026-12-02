@echo off
cd /d "%~dp0"
echo Installing required libraries (first time may take a minute)...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Could not install libraries. Is Python installed and added to PATH?
    pause
    exit /b
)
python gui.py
if errorlevel 1 pause
