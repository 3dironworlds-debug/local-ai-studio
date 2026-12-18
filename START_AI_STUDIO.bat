@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
 echo [First-time setup] Installing Python dependencies in .venv
 where py >nul 2>nul
 if %ERRORLEVEL% EQU 0 (py -3 -m venv .venv) else (python -m venv .venv)
 if errorlevel 1 goto :failed
 .venv\Scripts\python.exe -m pip install -r requirements.txt
 if errorlevel 1 goto :failed
)
echo.
echo [AI STUDIO] Open "Model Manager" in the UI to start GGUF / safetensors models.
echo [AI STUDIO] If an external server is already on port 8080, it will be used unchanged.
echo [AI STUDIO] Opening http://127.0.0.1:7860
start "" "http://127.0.0.1:7860"
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 7860
pause
exit /b 0
:failed
echo [ERROR] Setup failed. Python 3.10+ and pip are required.
pause
exit /b 1
