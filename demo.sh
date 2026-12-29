#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
mkdir -p results models

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_LOG="$DIR/results/demo_ollama.log"
export LLAMA_LOG="$DIR/results/demo_llama.log"

# Read saved config (demo_config.json) if present
read_cfg() {
  python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
key, default = sys.argv[1], sys.argv[2]
p = Path("demo_config.json")
if p.is_file():
    try:
        print(json.loads(p.read_text(encoding="utf-8")).get(key, default))
        raise SystemExit(0)
    except Exception:
        pass
print(default)
PY
}

KV_CACHE="$(read_cfg kv_cache_type f16)"
LLAMA_CTX="$(read_cfg llama_ctx 1024)"
NGL="$(read_cfg n_gpu_layers 0)"
THREADS="$(read_cfg n_threads 8)"
GGUF_NAME="$(read_cfg gguf_file "")"

# Auto-discover any .gguf model in ./models/
if [ -n "$GGUF_NAME" ] && [ -f "./models/$GGUF_NAME" ]; then
  GGUF="./models/$GGUF_NAME"
else
  GGUF="$(find ./models -maxdepth 1 -type f -name '*.gguf' | sort | head -n 1 || true)"
fi

export OLLAMA_KV_CACHE_TYPE="$KV_CACHE"
export OLLAMA_FLASH_ATTENTION=1

STARTED_OLLAMA=""
STARTED_LLAMA=""

cleanup() {
  echo ""
  echo "Останавливаю фоновые серверы..."
  [ -n "$STARTED_LLAMA" ] && kill "$STARTED_LLAMA" 2>/dev/null || true
  [ -n "$STARTED_OLLAMA" ] && kill "$STARTED_OLLAMA" 2>/dev/null || true
  wait 2>/dev/null || true
  echo "Готово."
}
trap cleanup EXIT INT TERM

# 1. Ollama (:11434)
if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[OK] Ollama уже запущена на :11434"
else
  echo "[..] Запускаю Ollama на :11434 (OLLAMA_KV_CACHE_TYPE=$KV_CACHE)..."
  : > "$OLLAMA_LOG"
  ollama serve > "$OLLAMA_LOG" 2>&1 &
  STARTED_OLLAMA=$!
  for _ in $(seq 1 40); do
    curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 0.5
  done
  echo "[OK] Ollama готова"
fi

# 2. llama.cpp server (:8080)
if curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
  echo "[OK] llama.cpp server уже запущен на :8080"
elif [ -n "$GGUF" ] && [ -x ".venv/bin/python" ]; then
  echo "[..] Запускаю llama.cpp ($GGUF, ctx=$LLAMA_CTX, ngl=$NGL, threads=$THREADS)..."
  : > "$LLAMA_LOG"
  .venv/bin/python -m llama_cpp.server \
    --model "$GGUF" \
    --host 127.0.0.1 --port 8080 \
    --n_ctx "$LLAMA_CTX" --n_gpu_layers "$NGL" --n_threads "$THREADS" \
    > "$LLAMA_LOG" 2>&1 &
  STARTED_LLAMA=$!
  for _ in $(seq 1 60); do
    curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1 && break
    sleep 0.5
  done
  echo "[OK] llama.cpp server готов"
else
  echo "[WARN] .gguf в ./models/ или .venv не найдены — запускаюсь только с Ollama."
fi

# 3. Ensure custom-llama exists (fast, reuses layer)
if command -v ollama >/dev/null 2>&1 && [ -f "./Modelfile" ]; then
  if ! ollama list 2>/dev/null | grep -q "^custom-llama"; then
    echo "[..] Создаю custom-llama из Modelfile..."
    ollama create custom-llama -f ./Modelfile >/dev/null || true
  fi
fi

echo "[..] Открываю TUI..."
exec uv run --no-project --python 3.12 --with textual --with psutil python3 "$DIR/demo_tui.py"
