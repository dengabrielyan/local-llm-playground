@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0"
if not exist results mkdir results
if not exist models mkdir models

set "OLLAMA_LOG=%cd%\results\demo_ollama.log"
set "LLAMA_LOG=%cd%\results\demo_llama.log"

REM Defaults (overridden by demo_config.json if present)
set "KV_CACHE=f16"
set "LLAMA_CTX=1024"
set "NGL=0"
set "THREADS=8"

if exist demo_config.json (
  for /f "usebackq delims=" %%i in (`python -c "import json; d=json.load(open('demo_config.json',encoding='utf-8')); print(d.get('kv_cache_type','f16'))"`) do set "KV_CACHE=%%i"
  for /f "usebackq delims=" %%i in (`python -c "import json; d=json.load(open('demo_config.json',encoding='utf-8')); print(d.get('llama_ctx',1024))"`) do set "LLAMA_CTX=%%i"
  for /f "usebackq delims=" %%i in (`python -c "import json; d=json.load(open('demo_config.json',encoding='utf-8')); print(d.get('n_gpu_layers',0))"`) do set "NGL=%%i"
  for /f "usebackq delims=" %%i in (`python -c "import json; d=json.load(open('demo_config.json',encoding='utf-8')); print(d.get('n_threads',8))"`) do set "THREADS=%%i"
)

set "OLLAMA_KV_CACHE_TYPE=%KV_CACHE%"
set "OLLAMA_FLASH_ATTENTION=1"

REM 1. Auto-discover first .gguf model in .\models\
set "GGUF="
for %%f in (models\*.gguf) do (
  if not defined GGUF set "GGUF=%%f"
)

REM 2. Start Ollama if not running
curl -sf http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
  echo [..] Запускаю Ollama на :11434 ^(OLLAMA_KV_CACHE_TYPE=%KV_CACHE%^)...
  type nul > "%OLLAMA_LOG%"
  start "LLM-Ollama" /min cmd /c "ollama serve > ""%OLLAMA_LOG%"" 2>&1"
  timeout /t 3 /nobreak >nul
) else (
  echo [OK] Ollama уже запущена на :11434
)

REM 3. Start llama.cpp server if .gguf and .venv exist
curl -sf http://127.0.0.1:8080/v1/models >nul 2>&1
if errorlevel 1 (
  if defined GGUF if exist ".venv\Scripts\python.exe" (
    echo [..] Запускаю llama.cpp ^(%GGUF%, ctx=%LLAMA_CTX%, ngl=%NGL%, threads=%THREADS%^)...
    type nul > "%LLAMA_LOG%"
    start "LLM-LlamaCPP" /min cmd /c "".venv\Scripts\python.exe" -m llama_cpp.server --model "%GGUF%" --host 127.0.0.1 --port 8080 --n_ctx %LLAMA_CTX% --n_gpu_layers %NGL% --n_threads %THREADS% > ""%LLAMA_LOG%"" 2>&1"
    timeout /t 4 /nobreak >nul
  ) else (
    echo [WARN] Положи любой .gguf в папку models\ и создай .venv с llama-cpp-python[server]. Запускаюсь с Ollama.
  )
) else (
  echo [OK] llama.cpp server уже запущен на :8080
)

REM 4. Launch TUI
where uv >nul 2>&1
if errorlevel 1 (
  python -m pip install -q textual psutil
  python demo_tui.py
) else (
  uv run --no-project --with textual --with psutil python demo_tui.py
)

REM Cleanup child console windows on exit
taskkill /FI "WINDOWTITLE eq LLM-LlamaCPP*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq LLM-Ollama*" /T /F >nul 2>&1
endlocal
