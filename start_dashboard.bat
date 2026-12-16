@echo off
cd /d "%~dp0"
echo Starting CCTV Face Recognition Attendance Dashboard...
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\python.exe" web_app.py
pause
