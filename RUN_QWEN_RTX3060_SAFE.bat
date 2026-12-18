@echo off
setlocal
cd /d "%~dp0"
title Qwen - RTX 3060 12GB - Local AI Studio

REM Put llama-server.exe and the fully-downloaded model files in this directory.
REM Conservative starting point: native 16,384 tokens, partial GPU offload.
REM "1,000,000 virtual" is implemented in Local AI Studio on disk, NOT here.
set "MODEL=model.gguf"
if not exist "%MODEL%" if exist "Qwen3.8-27B-Ridge-3.7bpw.gguf" set "MODEL=Qwen3.8-27B-Ridge-3.7bpw.gguf"
if not exist "%MODEL%" (
  echo ERROR: The completed model.gguf or Qwen3.8-27B-Ridge-3.7bpw.gguf is missing.
  echo .gguf.tmp and internet shortcuts are NOT model files.
  pause
  exit /b 1
)
if not exist "llama-server.exe" (
  echo ERROR: llama-server.exe is missing from this folder.
  pause
  exit /b 1
)
set "MMOPT="
if exist "mmproj.gguf" set MMOPT=--mmproj "mmproj.gguf"
if exist "mmproj-Qwen3.8-27B-BF16.gguf" set MMOPT=--mmproj "mmproj-Qwen3.8-27B-BF16.gguf"
echo Model: %MODEL%
echo Physical llama.cpp context: 16384 tokens
 echo Virtual indexed library: managed in Local AI Studio (1M+ searchable tokens)
echo GPU offload: 16 layers. If CUDA OOM: try -ngl 8.
echo.
llama-server.exe -m "%MODEL%" %MMOPT% --host 127.0.0.1 --port 8080 -c 16384 --parallel 1 --threads -1 -ngl 16 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --jinja
pause
