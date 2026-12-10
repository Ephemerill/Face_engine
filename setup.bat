@echo off
rem One-time setup for Face Engine. FaceEngine.exe runs this automatically on first start;
rem you can also run it by hand (again any time: finished steps are skipped).
rem   - installs uv (Python package manager) into .uv\ if it is not on PATH
rem   - creates .venv with Python 3.12 (uv downloads Python itself, nothing needs to be preinstalled)
rem   - NVIDIA GPU found: PyTorch CUDA 12.8 + TensorRT.  Otherwise: CPU PyTorch + OpenVINO (Intel NPU/iGPU/CPU)
rem   - downloads and prepares the models (setup_models.py)
setlocal
cd /d "%~dp0"
set "LAUNCHER="
if /i "%~1"=="/launcher" set "LAUNCHER=1"
title Face Engine setup

echo.
echo  ==== Face Engine setup ====
echo  This downloads several GB and can take 10-30 minutes. Keep this window open.
echo.

rem ---- uv ----
set "UV=uv"
where uv >nul 2>nul
if errorlevel 1 set "UV=%~dp0.uv\uv.exe"
if not "%UV%"=="uv" if not exist "%UV%" (
    echo [1/4] Installing uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$env:UV_INSTALL_DIR='%~dp0.uv'; $env:UV_NO_MODIFY_PATH='1'; irm https://astral.sh/uv/install.ps1 | iex"
    if not exist "%UV%" (
        echo [error] Could not install uv. Check the internet connection and run setup.bat again.
        goto :fail
    )
) else (
    echo [1/4] uv found.
)

rem ---- Python environment ----
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creating the Python 3.12 environment...
    "%UV%" venv .venv --python 3.12
    if errorlevel 1 goto :fail
) else (
    echo [2/4] Python environment found.
)
rem marks the setup as unfinished until the end: FaceEngine.exe reruns setup while this file exists
type nul > ".venv\.setup_pending"

rem ---- packages for this hardware ----
set "PY=.venv\Scripts\python.exe"
where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo [3/4] No NVIDIA GPU found: installing the CPU / Intel OpenVINO build...
    "%UV%" pip install --python "%PY%" torch torchvision
    if errorlevel 1 goto :fail
    "%UV%" pip install --python "%PY%" -r requirements-cpu.txt
    if errorlevel 1 goto :fail
) else (
    echo [3/4] NVIDIA GPU found: installing the CUDA 12.8 + TensorRT build...
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    "%UV%" pip install --python "%PY%" torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :fail
    "%UV%" pip install --python "%PY%" -r requirements-nvidia.txt
    if errorlevel 1 goto :fail
)

rem ---- models ----
echo [4/4] Downloading and preparing the models...
set "PYTHONUTF8=1"
"%PY%" setup_models.py
if errorlevel 1 goto :fail

del ".venv\.setup_pending" >nul 2>nul
echo.
echo  Setup complete. TensorRT engines (NVIDIA) are built on the first start, which takes a few extra minutes once.
if defined LAUNCHER (
    echo  Starting Face Engine...
    timeout /t 3 >nul
) else (
    echo  Start Face Engine with FaceEngine.exe.
    pause
)
exit /b 0

:fail
echo.
echo  [error] Setup failed (see the messages above). Fix the problem and run FaceEngine.exe or setup.bat again;
echo  finished steps are skipped.
pause
exit /b 1
