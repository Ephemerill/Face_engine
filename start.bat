@echo off
rem Starts Face Engine without FaceEngine.exe (for PCs whose policy blocks unsigned .exe files).
rem Runs the one-time setup first when needed. Errors stay visible in this window.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto :setup
if exist ".venv\.setup_pending" goto :setup
goto :run

:setup
call "%~dp0setup.bat" /launcher
if errorlevel 1 exit /b 1

:run
set "PYTHONUTF8=1"
echo Starting Face Engine (keep this window open; it shows errors if the app stops)...
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo Face Engine stopped with an error. Full log: data\faceengine.log
    pause
)
