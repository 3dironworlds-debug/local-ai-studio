@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo [Optional] Transformers safetensors engine. Can download several GB of packages.
echo [Notice] CUDA PyTorch wheels may require manual installation per https://pytorch.org/get-started/locally/
echo [Notice] Separate .venv-hf; your existing .venv and GGUF runtime stay untouched.
choice /M "Install optional safetensors runtime"
if errorlevel 2 exit /b 0
if not exist .venv-hf\Scripts\python.exe (
 where py >nul 2>nul
 if %errorlevel% EQU 0 (py -3 -m venv .venv-hf) else (python -m venv .venv-hf)
 if errorlevel 1 goto fail
)
.venv-hf\Scripts\python.exe -m pip install --upgrade pip
.venv-hf\Scripts\python.exe -m pip install -r requirements_hf.txt
if errorlevel 1 goto fail
.venv-hf\Scripts\python.exe -c "import torch; print('CUDA available:',torch.cuda.is_available());print('Torch:',torch.__version__)"
echo [OK] Transformers optional runtime installed.
pause
exit /b 0
:fail
echo [ERROR] Installation failed. Review the above pip / CUDA messages.
pause
exit /b 1
