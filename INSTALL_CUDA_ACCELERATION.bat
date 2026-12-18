@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
echo ================================================================
echo Local AI Studio - Optional NVIDIA CUDA acceleration (safetensors)
echo ================================================================
echo IMPORTANT: Several GB of wheels may be downloaded once.
echo This ONLY changes .venv-hf. Your .venv, data, models, llama.cpp are untouched.
echo GGUF CUDA acceleration requires a CUDA-enabled llama-server.exe;
echo installing PyTorch DOES NOT speed up llama.cpp GGUF inference.
echo.
where nvidia-smi.exe >nul 2>nul
if errorlevel 1 (
 echo [WARNING] nvidia-smi not found. Install/update the NVIDIA GPU driver.
) else (
 nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
)
choice /M "Install CUDA PyTorch in separate .venv-hf"
if errorlevel 2 exit /b 0
if not exist ".venv-hf\Scripts\python.exe" (
 where py >nul 2>nul
 if errorlevel 1 (python -m venv ".venv-hf") else (py -3 -m venv ".venv-hf")
 if errorlevel 1 goto failed
)
".venv-hf\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
REM Official PyTorch Windows CUDA 12.8 wheels; driver must be compatible.
".venv-hf\Scripts\python.exe" -m pip install --upgrade "torch==2.10.0" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
".venv-hf\Scripts\python.exe" -m pip install -r requirements_hf.txt
if errorlevel 1 goto failed
".venv-hf\Scripts\python.exe" -c "import sys,torch; print('Torch',torch.__version__); print('CUDA AVAILABLE:',torch.cuda.is_available()); print('CUDA device:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); sys.exit(0 if torch.cuda.is_available() else 2)"
if errorlevel 1 (
 echo [WARNING] PyTorch installed but CUDA unavailable. Update NVIDIA driver or check wheel.
 pause
 exit /b 2
)
echo [OK] Transformers can use both CUDA VRAM and CPU RAM with Accelerate offload.
pause
exit /b 0
:failed
echo [ERROR] Installer stopped. Read errors above; previous application remains intact.
pause
exit /b 1
