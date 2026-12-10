@echo off
cd /d %~dp0
py -3.11 -m venv venv || (echo Python 3.11 is required: https://www.python.org/downloads/release/python-3119/ & pause & exit /b 1)
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Setup complete. Now double-click run_dashboard.bat
pause
