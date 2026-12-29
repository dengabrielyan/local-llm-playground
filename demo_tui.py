#!/usr/bin/env python3
"""OTUS Local Playground TUI - sleek btop-style 3-pane TUI for local LLM inference.

Left pane (full height):   Ollama (:11434) live telemetry + clean logs
Top-right pane:            llama.cpp (:8080) live telemetry + clean logs
Bottom-right pane:         Interactive chat, model switcher, SYSTEM editor
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import psutil
from rich.markup import escape as rich_escape
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Input, RichLog, Static, TextArea

PRACTICE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = PRACTICE_DIR / "demo_config.json"
MODELS_DIR = PRACTICE_DIR / "models"
OLLAMA_URL = "http://127.0.0.1:11434"
LLAMA_URL = "http://127.0.0.1:8080"
OLLAMA_LOG = Path(os.environ.get("OLLAMA_LOG", str(PRACTICE_DIR / "results" / "demo_ollama.log")))
LLAMA_LOG = Path(os.environ.get("LLAMA_LOG", str(PRACTICE_DIR / "results" / "demo_llama.log")))


def load_config() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "temperature": 0.2,
        "num_ctx": 4096,
        "llama_ctx": 1024,
        "num_predict": 512,
        "keep_alive": "5m",
        "kv_cache_type": "f16",
        "n_gpu_layers": 0,
        "n_threads": max(2, (os.cpu_count() or 4) - 2),
        "gguf_file": "",
    }
    if CONFIG_FILE.is_file():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            defaults.update({k: v for k, v in saved.items() if k in defaults})
        except Exception:
            pass
    return defaults


def save_config(cfg: dict[str, Any]) -> None:
    try:
        CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def discover_ggufs() -> list[str]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(p.name for p in MODELS_DIR.glob("*.gguf") if p.is_file())


def discover_ollama_models() -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=0.7) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [m["name"].replace(":latest", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []

LONG_SAMPLE = (
    "Сравни Ollama и llama.cpp для локального запуска LLM на ноутбуке без GPU. "
    "Нужен небольшой Python-сервис с одним пользователем, приватными данными и контролем контекста. "
    "Ответь коротко в 3 пунктах."
)

# Keep only high-signal telemetry lines
OLLAMA_KEEP_RE = re.compile(
    r"(prompt eval time|eval time|\btotal time|cache is enabled|POST\s+\"/api/chat\"|"
    r"POST\s+\"/v1/|ERROR|WARN|CPU\s+model buffer|CPU_REPACK)",
    re.IGNORECASE,
)
OLLAMA_SKIP_RE = re.compile(
    r"(GET\s+\"/api/tags\"|GET\s+\"/api/ps\"|sampler chain|mirostat|repeat_last_n|top_k|"
    r"find_better|looking for better|selected slot|all slots are idle|graphs reused|"
    r"graph reallocs|init_sampler|update_prompt|prompt_save|cache restore|release:|"
    r"n_ctx_slot|new prompt)",
    re.IGNORECASE,
)

LLAMA_KEEP_RE = re.compile(
    r"(n_ctx\s*=|n_batch\s*=|n_ubatch\s*=|flash_attn|output buffer size|Uvicorn running|"
    r"prompt eval time|eval time|\btotal time|POST\s+/v1/|ERROR|WARN|CPU_Mapped|CPU_REPACK)",
    re.IGNORECASE,
)
LLAMA_SKIP_RE = re.compile(
    r"(repack:|llama_kv_cache:\s+layer|load_tensors:\s+layer|GET\s+/v1/models|"
    r"set_abort_callback|freq_|n_outputs_max|n_rs_seq|failed to mlock)",
    re.IGNORECASE,
)


def fmt_md(text: str) -> str:
    """Safely escape Rich markup and convert **bold** to [b]...[/b]."""
    safe = rich_escape(text)
    return re.sub(r"\*\*([^\n*]+)\*\*", r"[b]\1[/b]", safe)


def http_ok(url: str, timeout: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def rss_mb(pattern: str) -> float:
    """Cross-platform RSS memory (Windows, Linux, macOS) via psutil."""
    pat = pattern.lower()
    total = 0
    for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if pat in name or pat in cmd:
                mem = proc.info.get("memory_info")
                if mem:
                    total += mem.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return round(total / (1024 * 1024), 0)


def ram_info() -> tuple[float, float, float]:
    vm = psutil.virtual_memory()
    total = vm.total / (1024**3)
    avail = vm.available / (1024**3)
    return round(total - avail, 1), round(total, 1), round(avail, 1)


def ollama_ps_summary() -> str:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=0.6) as r:
            data = json.loads(r.read().decode("utf-8"))
        models = data.get("models", [])
        if not models:
            return "ждёт запрос"
        m = models[0]
        sz_gb = m.get("size", 0) / (1024**3)
        return f"{m.get('name', '?')} · {sz_gb:.2f} ГиБ · ctx={m.get('context_length', '?')}"
    except Exception:
        return "offline"


def ollama_stream(
    model: str,
    prompt: str,
    num_predict: int = 512,
    temperature: float = 0.2,
    num_ctx: int = 4096,
    keep_alive: str = "5m",
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat", data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    ttft = None
    chunks: list[str] = []
    final: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            c = obj.get("message", {}).get("content", "")
            if c:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(c)
            if obj.get("done"):
                final = obj
                break
    total_s = time.perf_counter() - t0
    load_ms = final.get("load_duration", 0) / 1e6
    pp_tok = int(final.get("prompt_eval_count", 0))
    pp_cached = int(final.get("prompt_eval_cached_count", 0))
    pp_ms = final.get("prompt_eval_duration", 0) / 1e6
    pp_tps = pp_tok / (pp_ms / 1000) if pp_ms > 0 else 0.0
    ev_tok = int(final.get("eval_count", 0))
    ev_ms = final.get("eval_duration", 0) / 1e6
    ev_tps = ev_tok / (ev_ms / 1000) if ev_ms > 0 else 0.0
    return {
        "engine": "ollama",
        "model": model,
        "text": "".join(chunks).strip(),
        "ttft": round(ttft or total_s, 2),
        "total": round(total_s, 2),
        "load_ms": round(load_ms, 1),
        "pp_tok": pp_tok,
        "pp_cached": pp_cached,
        "pp_ms": round(pp_ms, 1),
        "pp_tps": round(pp_tps, 1),
        "ev_tok": ev_tok,
        "ev_ms": round(ev_ms, 1),
        "ev_tps": round(ev_tps, 2),
    }


def llama_stream(prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> dict[str, Any]:
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{LLAMA_URL}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    ttft = None
    chunks: list[str] = []
    n_tok = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            d = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if d:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(d)
                n_tok += 1
    total_s = time.perf_counter() - t0
    ttft_s = ttft or total_s
    gen_s = max(total_s - ttft_s, 0.0)
    ev_tps = round((n_tok - 1) / gen_s, 2) if (n_tok >= 2 and gen_s >= 0.02) else 0.0
    return {
        "engine": "llama.cpp",
        "model": "Llama-3.2-3B-Q4_K_M",
        "text": "".join(chunks).strip(),
        "ttft": round(ttft_s, 2),
        "total": round(total_s, 2),
        "ev_tok": n_tok,
        "ev_ms": round(gen_s * 1000, 1),
        "ev_tps": ev_tps,
    }


def run_cmd(args: list[str], timeout: int = 40) -> str:
    try:
        res = subprocess.run(args, cwd=str(PRACTICE_DIR), capture_output=True, text=True, timeout=timeout)
        return (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip() or "(пусто)"
    except Exception as exc:
        return f"Ошибка: {exc}"


def format_ollama_line(line: str) -> str | None:
    s = line.strip()
    if not s or OLLAMA_SKIP_RE.search(s) or not OLLAMA_KEEP_RE.search(s):
        return None
    if "prompt eval time" in s:
        return f"[b #4ea1ff]PREFILL[/]  {rich_escape(s.split('prompt eval time =', 1)[-1].strip())}"
    if "eval time" in s and "prompt" not in s:
        return f"[b #2ecc71]DECODE [/]  {rich_escape(s.split('eval time =', 1)[-1].strip())}"
    if "total time" in s:
        return f"[b #a69ce6]TOTAL  [/]  {rich_escape(s.split('total time =', 1)[-1].strip())}\n[dim]{'─'*46}[/]"
    if "POST" in s:
        m = re.search(r"(\d{2}:\d{2}:\d{2}).*?\|\s*([\d.]+[a-zµ]+)\s*\|\s*.*?POST\s+(\S+)", s)
        if m:
            return f"[b #ffd43b]REQ    [/]  {m.group(1)}  POST {m.group(3)}  [dim]({m.group(2)})[/]"
        return f"[b #ffd43b]REQ    [/]  {rich_escape(s)}"
    if "cache is enabled" in s:
        return f"[#f5b041]CACHE  [/]  {rich_escape(s.split('load_model:', 1)[-1].strip())}"
    return f"[dim]{rich_escape(s[:140])}[/]"


def format_llama_line(line: str) -> str | None:
    s = line.strip()
    if not s or LLAMA_SKIP_RE.search(s) or not LLAMA_KEEP_RE.search(s):
        return None
    if "prompt eval time" in s:
        return f"[b #4ea1ff]PREFILL[/]  {rich_escape(s.split('prompt eval time =', 1)[-1].strip())}"
    if "eval time" in s and "prompt" not in s:
        return f"[b #2ecc71]DECODE [/]  {rich_escape(s.split('eval time =', 1)[-1].strip())}"
    if "total time" in s:
        return f"[b #a69ce6]TOTAL  [/]  {rich_escape(s.split('total time =', 1)[-1].strip())}\n[dim]{'─'*46}[/]"
    if "Uvicorn" in s:
        return "[b #2ecc71]READY  [/]  http://127.0.0.1:8080"
    if "POST" in s:
        return f"[b #ffd43b]REQ    [/]  {rich_escape(s)}"
    return f"[#8e99b0]{rich_escape(re.sub(r'^llama_(context|tensors):\s*', '', s)[:140])}[/]"


class SystemPromptModal(ModalScreen[dict[str, str] | None]):
    BINDINGS = [("escape", "dismiss_cancel", "Отмена")]

    CSS = """
    SystemPromptModal {
        align: center middle;
        background: rgba(5, 6, 10, 0.82);
    }
    #mf-dialog {
        width: 94;
        height: 36;
        max-height: 92%;
        background: #141722;
        border: round #6c5ce7;
        padding: 1 2 0 2;
        overflow: hidden;
    }
    #mf-body {
        height: 1fr;
        scrollbar-size: 0 0;
        padding-bottom: 1;
    }
    .mf-section {
        color: #a69ce6;
        text-style: bold;
        margin: 1 0 0 0;
        height: 1;
    }
    .mf-section-first {
        color: #a69ce6;
        text-style: bold;
        margin: 0;
        height: 1;
    }
    .mf-section-dim {
        color: #f5b041;
        text-style: bold;
        margin: 1 0 0 0;
        height: 1;
    }
    .mf-row {
        height: 1;
        margin-top: 1;
    }
    .mf-lbl {
        width: 30;
        color: #eef0f7;
        content-align: left middle;
    }
    .mf-num {
        width: 12;
        height: 1;
        border: none;
        padding: 0 1;
        background: #090b10;
        color: #ffd43b;
        margin-right: 2;
    }
    .mf-num:focus {
        background: #1f2438;
        color: #ffffff;
    }
    .mf-desc {
        width: 1fr;
        color: #8f98ad;
        content-align: left middle;
    }
    #mf-presets {
        height: 1;
        margin: 1 0 1 0;
    }
    Button.preset {
        height: 1;
        min-width: 9;
        border: none;
        margin-right: 1;
        background: #23273a;
        color: #eef0f7;
        padding: 0 2;
    }
    Button.preset:hover { background: #3f299a; color: #fff; }
    #mf-system {
        height: 5;
        background: #090b10;
        border: solid #2c3144;
        scrollbar-size: 0 0;
    }
    #mf-actions {
        height: auto;
        dock: bottom;
        background: #141722;
        border-top: solid #2c3144;
        padding: 1 0;
        align-horizontal: right;
    }
    #mf-save {
        height: 1; border: none; background: #5a3fd4; color: #fff;
        text-style: bold; padding: 0 2; margin-left: 1;
    }
    #mf-save:hover { background: #6f55eb; }
    #mf-cancel {
        height: 1; border: none; background: #23273a; color: #dce0ee; padding: 0 2;
    }
    """

    PRESETS = {
        "preset-idk": ("0.2", "Ты ассистент, который всегда отвечает, что не знает ответ на вопрос!"),
        "preset-cat": ("0.7", "Всегда начинай свой ответ со слова МЯУ! Например: МЯУ! Привет!"),
        "preset-pirate": ("0.8", "Ты старый пират. Отвечай коротко по-русски и начинай каждую фразу с «Аррр!»."),
        "preset-senior": ("0.5", "Ты уставший senior DevOps. Отвечай коротко с сарказмом и всегда советуй смотреть логи."),
        "preset-poem": ("0.9", "Отвечай только коротким четверостишием на русском языке."),
    }

    def __init__(self, cfg: dict[str, Any], system: str) -> None:
        super().__init__()
        self._cfg = dict(cfg)
        self._system = system

    def action_dismiss_cancel(self) -> None:
        self.dismiss(None)

    def compose(self) -> ComposeResult:
        dlg = Vertical(id="mf-dialog")
        dlg.border_title = " Настройки моделей и custom-llama "
        with dlg:
            with VerticalScroll(id="mf-body"):
                yield Static("── Применяется сразу (без перезапуска) ──", classes="mf-section-first")
                with Horizontal(classes="mf-row"):
                    yield Static("Температура (0.0 - 1.5)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["temperature"]), id="mf-temp", classes="mf-num")
                    yield Static("ниже = строже, выше = креативнее", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Контекст Ollama (num_ctx)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["num_ctx"]), id="mf-ctx", classes="mf-num")
                    yield Static("сколько токенов модель «помнит»", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Макс. длина ответа (max_tok)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["num_predict"]), id="mf-pred", classes="mf-num")
                    yield Static("512..1024 или -1 (без обрезки)", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Кэш в RAM (keep_alive)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["keep_alive"]), id="mf-keep", classes="mf-num")
                    yield Static("5m / 30m держит в RAM; 0 = выгрузить", classes="mf-desc")

                yield Static("── Применяется при перезапуске demo.sh / demo.bat ──", classes="mf-section-dim")
                with Horizontal(classes="mf-row"):
                    yield Static("Сжатие KV-кэша (kv_cache)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["kv_cache_type"]), id="mf-kv", classes="mf-num")
                    yield Static("f16 (точно) · q8_0 / q4_0 (меньше RAM)", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Слои на GPU (n_gpu_layers)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["n_gpu_layers"]), id="mf-ngl", classes="mf-num")
                    yield Static("0 = только CPU · -1 = все в VRAM", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Контекст llama.cpp", classes="mf-lbl")
                    yield Input(value=str(self._cfg["llama_ctx"]), id="mf-lctx", classes="mf-num")
                    yield Static("для 15 ГБ RAM лучше 1024 - 2048", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Потоки CPU (llama.cpp)", classes="mf-lbl")
                    yield Input(value=str(self._cfg["n_threads"]), id="mf-thr", classes="mf-num")
                    yield Static("сколько потоков отдать под генерацию", classes="mf-desc")
                with Horizontal(classes="mf-row"):
                    yield Static("Файл GGUF (models/)", classes="mf-lbl")
                    yield Input(value=str(self._cfg.get("gguf_file", "")), id="mf-gguf", classes="mf-num")
                    yield Static("пусто = первый .gguf в папке models/", classes="mf-desc")

                yield Static("── Системный промпт (SYSTEM для custom-llama) ──", classes="mf-section")
                with Horizontal(id="mf-presets"):
                    yield Button("Не знаю", id="preset-idk", classes="preset")
                    yield Button("Кот (МЯУ)", id="preset-cat", classes="preset")
                    yield Button("Пират", id="preset-pirate", classes="preset")
                    yield Button("Злой DevOps", id="preset-senior", classes="preset")
                    yield Button("Стихами", id="preset-poem", classes="preset")
                yield TextArea(text=self._system, id="mf-system")
            with Horizontal(id="mf-actions"):
                yield Button("Отмена", id="mf-cancel")
                yield Button("Сохранить и пересобрать", id="mf-save")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in self.PRESETS:
            t, sys_txt = self.PRESETS[bid]
            self.query_one("#mf-temp", Input).value = t
            self.query_one("#mf-system", TextArea).text = sys_txt
        elif bid == "mf-cancel":
            self.dismiss(None)
        elif bid == "mf-save":
            self.dismiss(
                {
                    "temperature": self.query_one("#mf-temp", Input).value.strip() or "0.2",
                    "num_ctx": self.query_one("#mf-ctx", Input).value.strip() or "4096",
                    "num_predict": self.query_one("#mf-pred", Input).value.strip() or "512",
                    "keep_alive": self.query_one("#mf-keep", Input).value.strip() or "5m",
                    "kv_cache_type": self.query_one("#mf-kv", Input).value.strip() or "f16",
                    "n_gpu_layers": self.query_one("#mf-ngl", Input).value.strip() or "0",
                    "llama_ctx": self.query_one("#mf-lctx", Input).value.strip() or "1024",
                    "n_threads": self.query_one("#mf-thr", Input).value.strip() or "8",
                    "gguf_file": self.query_one("#mf-gguf", Input).value.strip(),
                    "system": self.query_one("#mf-system", TextArea).text.strip(),
                }
            )


class PlaygroundTUI(App):
    CSS = """
    Screen {
        background: #0a0c12;
        color: #eef0f7;
    }
    RichLog {
        scrollbar-size: 0 0;
    }
    #root {
        height: 1fr;
        padding: 0 1;
    }
    /* Sleek btop-style rounded frames */
    #left-col {
        width: 1fr;
        border: round #3f299a;
        border-title-color: #c5bdf9;
        border-title-style: bold;
        padding: 0 1;
        margin-right: 1;
        background: #0e1018;
    }
    #right-col {
        width: 1.2fr;
    }
    #llama-top {
        height: 36%;
        border: round #275d9e;
        border-title-color: #8cc4ff;
        border-title-style: bold;
        padding: 0 1;
        background: #0e1018;
    }
    #chat-bottom {
        height: 64%;
        border: round #4f46a5;
        border-title-color: #d6d0ff;
        border-title-style: bold;
        padding: 0 1;
        background: #0e1018;
    }
    .stats-card {
        height: auto;
        background: #151826;
        border-left: thick #6c5ce7;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    #ll-stats {
        border-left: thick #4ea1ff;
    }
    .log-box {
        height: 1fr;
        background: #090b10;
        padding: 0 1;
    }
    .pill-row {
        height: 1;
        margin: 0 0 1 0;
        overflow-x: auto;
        scrollbar-size: 0 0;
    }
    .row-lbl {
        width: 9;
        color: #7f879c;
        content-align: left middle;
    }
    Button.pill {
        height: 1;
        min-width: 10;
        border: none;
        padding: 0 2;
        margin-right: 1;
        background: #1e2233;
        color: #c7cde0;
    }
    Button.pill:hover { background: #2c2554; color: #fff; }
    Button.pill.active { background: #5a3fd4; color: #ffffff; text-style: bold; }
    Button.act {
        height: 1;
        min-width: 8;
        border: none;
        padding: 0 2;
        margin-right: 1;
        background: #152540;
        color: #9ecaff;
    }
    Button.act:hover { background: #1e3b68; color: #fff; }
    #chat-log {
        height: 1fr;
        background: #090b10;
        border: solid #1f2436;
        padding: 0 1;
    }
    #input-row {
        height: 3;
        margin-top: 0;
    }
    #prompt-input {
        width: 1fr;
        background: #141724;
        border: round #3f299a;
    }
    #prompt-input:focus {
        border: round #8f80ff;
    }
    #btn-send {
        height: 3;
        width: 13;
        margin-left: 1;
        border: none;
        background: #5a3fd4;
        color: #fff;
        text-style: bold;
    }
    #btn-send:hover { background: #6e52eb; }
    #btn-long {
        height: 3;
        width: 15;
        margin-left: 1;
        border: none;
        background: #0b4a96;
        color: #fff;
    }
    #btn-long:hover { background: #1460bd; }
    """

    BINDINGS = [
        ("1", "select_idx(0)", "Модель 1"),
        ("2", "select_idx(1)", "Модель 2"),
        ("3", "select_idx(2)", "Модель 3"),
        ("4", "select_idx(3)", "Модель 4"),
        ("ctrl+s", "edit_system", "Настройки"),
        ("ctrl+m", "show_modelfile", "Modelfile"),
        ("ctrl+b", "run_bench", "Замер"),
        ("ctrl+l", "clear_chat", "Очистить"),
        ("q", "quit", "Выход"),
    ]

    def __init__(self) -> None:
        super().__init__()
        cfg = load_config()
        self.cfg = cfg
        self.model_targets = self._build_targets()
        self._tgt_btn_map: dict[str, str] = {}
        self.target = "custom-llama" if "custom-llama" in self.model_targets else self.model_targets[0]
        self.cfg_temp = float(cfg["temperature"])
        self.cfg_ctx = int(cfg["num_ctx"])
        self.cfg_num_predict = int(cfg["num_predict"])
        self.cfg_keep_alive = str(cfg["keep_alive"])
        self._ol_pos = 0
        self._ll_pos = 0
        self._busy = False
        self._last_ol_stats = "[dim]Жду первый запрос к Ollama...[/]"
        self._last_ll_stats = "[dim]Жду первый запрос к llama.cpp...[/]"

    @staticmethod
    def _build_targets() -> list[str]:
        found = discover_ollama_models()
        preferred = ["llama3.2:3b", "custom-llama"]
        ordered: list[str] = []
        for m in preferred:
            if m in found and m not in ordered:
                ordered.append(m)
        for m in sorted(found):
            if m not in ordered:
                ordered.append(m)
        if not ordered:
            ordered = ["llama3.2:3b", "custom-llama"]
        return [*ordered, "llama.cpp", "router"]

    def compose(self) -> ComposeResult:
        with Horizontal(id="root"):
            left = Vertical(id="left-col")
            left.border_title = " OLLAMA :11434 "
            with left:
                yield Static("", id="ol-stats", classes="stats-card", markup=True)
                yield RichLog(id="ol-log", classes="log-box", markup=True, wrap=True, max_lines=140)

            with Vertical(id="right-col"):
                top = Vertical(id="llama-top")
                top.border_title = " LLAMA.CPP :8080 "
                with top:
                    yield Static("", id="ll-stats", classes="stats-card", markup=True)
                    yield RichLog(id="ll-log", classes="log-box", markup=True, wrap=True, max_lines=80)

                bot = Vertical(id="chat-bottom")
                bot.border_title = f" ЧАТ · активен: {self.target} "
                with bot:
                    with Horizontal(id="model-row", classes="pill-row"):
                        yield Static("Модель:", classes="row-lbl")
                        self._tgt_btn_map = {}
                        for idx, name in enumerate(self.model_targets):
                            bid = f"tgt-{idx}"
                            self._tgt_btn_map[bid] = name
                            cls = "pill active" if name == self.target else "pill"
                            yield Button(name, id=bid, classes=cls)
                    with Horizontal(classes="pill-row"):
                        yield Static("Демо:", classes="row-lbl")
                        yield Button("Modelfile", id="act-modelfile", classes="act")
                        yield Button("⚙ Настройки", id="act-system", classes="act")
                        yield Button("Сравнить 2", id="act-compare", classes="act")
                        yield Button("Замер", id="act-bench", classes="act")
                        yield Button("ollama ps", id="act-ps", classes="act")
                        yield Button("Очистить", id="act-clear", classes="act")
                    yield RichLog(id="chat-log", markup=True, wrap=True, max_lines=220)
                    with Horizontal(id="input-row"):
                        yield Input(
                            placeholder="Введи вопрос для модели и нажми Enter...",
                            id="prompt-input",
                        )
                        yield Button("Отправить", id="btn-send")
                        yield Button("Длинный >200", id="btn-long")
        yield Footer()

    def on_mount(self) -> None:
        self.set_interval(1.0, self.refresh_telemetry)
        self.refresh_telemetry()
        self.query_one("#ol-stats", Static).update(self._last_ol_stats)
        self.query_one("#ll-stats", Static).update(self._last_ll_stats)
        chat = self.query_one("#chat-log", RichLog)
        chat.write("[b #a69ce6]OTUS Local Playground готов![/] Напиши вопрос снизу или жми [b]Сравнить 2[/] / [b]⚙ Настройки[/].")
        chat.write("[dim]Ctrl+S настройки (ctx/kv_cache/max_tok/SYSTEM) · Ctrl+B замер · Ctrl+L очистить · 1-4 модель · Q выход[/]")
        ggufs = discover_ggufs()
        if ggufs:
            chat.write(f"[dim]Найдены GGUF в models/: {rich_escape(', '.join(ggufs))}[/]")
        self.query_one("#prompt-input", Input).focus()

    def _tail_filtered(self, path: Path, pos: int, widget: RichLog, formatter) -> int:
        if not path.is_file():
            return pos
        try:
            sz = path.stat().st_size
            if sz < pos:
                pos = 0
            if sz == pos:
                return pos
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(pos)
                chunk = fh.read()
                new_pos = fh.tell()
            for line in chunk.splitlines():
                fmt = formatter(line)
                if fmt:
                    widget.write(fmt)
            return new_pos
        except OSError:
            return pos

    def refresh_telemetry(self) -> None:
        ol_up = http_ok(f"{OLLAMA_URL}/api/tags")
        ll_up = http_ok(f"{LLAMA_URL}/v1/models")
        ol_rss = rss_mb("ollama")
        ll_rss = rss_mb("llama_cpp.server")
        used, total, avail = ram_info()
        ol_ps = ollama_ps_summary() if ol_up else "offline"

        ol_dot = "● UP" if ol_up else "○ OFF"
        ll_dot = "● UP" if ll_up else "○ OFF"

        self.query_one("#left-col").border_title = f" OLLAMA :11434 · {ol_dot} · {ol_rss:.0f} МиБ · {ol_ps} "
        self.query_one("#llama-top").border_title = f" LLAMA.CPP :8080 · {ll_dot} · {ll_rss:.0f} МиБ · RAM {used}/{total} ГиБ (св. {avail}) "
        self._ol_pos = self._tail_filtered(OLLAMA_LOG, self._ol_pos, self.query_one("#ol-log", RichLog), format_ollama_line)
        self._ll_pos = self._tail_filtered(LLAMA_LOG, self._ll_pos, self.query_one("#ll-log", RichLog), format_llama_line)

    def _update_ol_stats(self, r: dict[str, Any]) -> None:
        cache_note = f"{r['pp_cached']}/{r['pp_tok']} ток."
        self._last_ol_stats = (
            f"[b #c5bdf9]{r['model']}[/]   │   TTFT [b #ffd43b]{r['ttft']} с[/]   │   "
            f"Load [dim]{r['load_ms']} мс[/]   │   Всего {r['total']} с\n"
            f"Prefill [b #4ea1ff]{r['pp_ms']} мс ({r['pp_tps']} tok/s)[/]   │   "
            f"Decode [b #2ecc71]{r['ev_tok']} ток. ({r['ev_tps']} tok/s)[/]   │   Кэш {cache_note}"
        )
        self.query_one("#ol-stats", Static).update(self._last_ol_stats)

    def _update_ll_stats(self, r: dict[str, Any]) -> None:
        self._last_ll_stats = (
            f"[b #8cc4ff]OpenAI /v1/chat/completions[/]   │   TTFT [b #ffd43b]{r['ttft']} с[/]   │   "
            f"Decode [b #2ecc71]{r['ev_tok']} ток. ({r['ev_tps']} tok/s)[/]   │   Всего {r['total']} с"
        )
        self.query_one("#ll-stats", Static).update(self._last_ll_stats)

    def action_select_idx(self, idx: int) -> None:
        if 0 <= idx < len(self.model_targets):
            self.action_set_target(self.model_targets[idx])

    def action_set_target(self, target: str) -> None:
        if target not in self.model_targets:
            return
        self.target = target
        for bid, name in self._tgt_btn_map.items():
            self.query_one(f"#{bid}", Button).set_class(name == target, "active")
        self._refresh_chat_title()

    def _refresh_chat_title(self) -> None:
        self.query_one("#chat-bottom").border_title = (
            f" ЧАТ · {self.target} · ctx={self.cfg_ctx} · max={self.cfg_num_predict} · cache={self.cfg_keep_alive} · kv={self.cfg['kv_cache_type']} "
        )

    def _submit_from_input(self) -> None:
        inp = self.query_one("#prompt-input", Input)
        text = inp.value.strip()
        if not text:
            return
        if self._busy:
            self.notify("Модель ещё отвечает...", severity="warning")
            return
        inp.value = ""  # Clear immediately on send!
        self._send_prompt(text)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in self._tgt_btn_map:
            self.action_set_target(self._tgt_btn_map[bid])
        elif bid == "act-modelfile":
            self.action_show_modelfile()
        elif bid == "act-system":
            self.action_edit_system()
        elif bid == "act-compare":
            self.action_compare_models()
        elif bid == "act-bench":
            self.action_run_bench()
        elif bid == "act-ps":
            self._show_ps()
        elif bid == "act-clear":
            self.action_clear_chat()
        elif bid == "btn-send":
            self._submit_from_input()
        elif bid == "btn-long":
            if self._busy:
                self.notify("Модель ещё отвечает...", severity="warning")
                return
            self.action_set_target("router")
            self.query_one("#prompt-input", Input).value = ""
            self._send_prompt(LONG_SAMPLE)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "prompt-input":
            self._submit_from_input()

    def action_clear_chat(self) -> None:
        self.query_one("#chat-log", RichLog).clear()

    @work(thread=True)
    def _send_prompt(self, prompt: str) -> None:
        self._busy = True
        chat = self.query_one("#chat-log", RichLog)
        try:
            self.call_from_thread(chat.write, f"\n[b #ffffff]Вы[/] [dim]({len(prompt)} симв.):[/] {rich_escape(prompt)}")
            tgt = self.target
            if tgt == "router":
                if len(prompt) > 200:
                    self.call_from_thread(chat.write, "[#4ea1ff]→ router выбрал llama.cpp (:8080, >200 симв.)[/]")
                    r = llama_stream(prompt, max_tokens=self.cfg_num_predict, temperature=self.cfg_temp)
                    self.call_from_thread(self._update_ll_stats, r)
                    self.call_from_thread(chat.write, f"[b #4ea1ff]llama.cpp:[/] {fmt_md(r['text'])}")
                    self.call_from_thread(chat.write, f"[dim]TTFT {r['ttft']} с · {r['ev_tps']} tok/s · {r['ev_tok']} ток.[/]")
                else:
                    self.call_from_thread(chat.write, "[#a69ce6]→ router выбрал custom-llama (:11434, ≤200 симв.)[/]")
                    r = ollama_stream(
                        "custom-llama", prompt,
                        num_predict=self.cfg_num_predict, temperature=self.cfg_temp,
                        num_ctx=self.cfg_ctx, keep_alive=self.cfg_keep_alive,
                    )
                    self.call_from_thread(self._update_ol_stats, r)
                    self.call_from_thread(chat.write, f"[b #a69ce6]custom-llama:[/] {fmt_md(r['text'])}")
                    self.call_from_thread(chat.write, f"[dim]TTFT {r['ttft']} с · prefill {r['pp_ms']} мс · {r['ev_tps']} tok/s · кэш {r['pp_cached']}/{r['pp_tok']}[/]")
            elif tgt == "llama.cpp":
                r = llama_stream(prompt, max_tokens=self.cfg_num_predict, temperature=self.cfg_temp)
                self.call_from_thread(self._update_ll_stats, r)
                self.call_from_thread(chat.write, f"[b #4ea1ff]llama.cpp:[/] {fmt_md(r['text'])}")
                self.call_from_thread(chat.write, f"[dim]TTFT {r['ttft']} с · {r['ev_tps']} tok/s · {r['ev_tok']} ток.[/]")
            else:
                r = ollama_stream(
                    tgt, prompt,
                    num_predict=self.cfg_num_predict, temperature=self.cfg_temp,
                    num_ctx=self.cfg_ctx, keep_alive=self.cfg_keep_alive,
                )
                self.call_from_thread(self._update_ol_stats, r)
                col = "#a69ce6" if tgt == "custom-llama" else "#2ecc71"
                self.call_from_thread(chat.write, f"[b {col}]{tgt}:[/] {fmt_md(r['text'])}")
                self.call_from_thread(chat.write, f"[dim]TTFT {r['ttft']} с · prefill {r['pp_ms']} мс · {r['ev_tps']} tok/s · кэш {r['pp_cached']}/{r['pp_tok']}[/]")
        except Exception as exc:
            self.call_from_thread(chat.write, f"[b #ff5c6c]Ошибка:[/] {rich_escape(str(exc))}")
        finally:
            self._busy = False

    def _parse_modelfile(self) -> tuple[str, str, str]:
        txt = (PRACTICE_DIR / "Modelfile").read_text(encoding="utf-8")
        tm = re.search(r"PARAMETER\s+temperature\s+([0-9.]+)", txt)
        cm = re.search(r"PARAMETER\s+num_ctx\s+(\d+)", txt)
        sm = re.search(r'SYSTEM\s+"""(.*?)"""', txt, re.DOTALL)
        return (
            tm.group(1) if tm else "0.2",
            cm.group(1) if cm else "4096",
            sm.group(1).strip() if sm else "",
        )

    def action_edit_system(self) -> None:
        if self._busy:
            self.notify("Подожди завершения текущего запроса...", severity="warning")
            return
        temp, ctx, sys_txt = self._parse_modelfile()
        cfg = dict(self.cfg)
        cfg["temperature"] = self.cfg_temp
        cfg["num_ctx"] = self.cfg_ctx
        cfg["num_predict"] = self.cfg_num_predict
        cfg["keep_alive"] = self.cfg_keep_alive
        self.push_screen(SystemPromptModal(cfg, sys_txt), self._apply_modelfile)

    @work(thread=True)
    def _apply_modelfile(self, result: dict[str, str] | None) -> None:
        if not result:
            return
        self._busy = True
        chat = self.query_one("#chat-log", RichLog)
        try:
            try:
                self.cfg_temp = float(result["temperature"])
            except ValueError:
                self.cfg_temp = 0.2
            try:
                self.cfg_ctx = max(256, int(result["num_ctx"]))
            except ValueError:
                self.cfg_ctx = 4096
            try:
                self.cfg_num_predict = int(result["num_predict"])
            except ValueError:
                self.cfg_num_predict = 512
            self.cfg_keep_alive = result["keep_alive"] or "5m"
            kv = result["kv_cache_type"] if result["kv_cache_type"] in ("f16", "q8_0", "q4_0") else "f16"
            try:
                ngl = int(result["n_gpu_layers"])
            except ValueError:
                ngl = 0
            try:
                lctx = max(256, int(result["llama_ctx"]))
            except ValueError:
                lctx = 1024
            try:
                thr = max(1, int(result["n_threads"]))
            except ValueError:
                thr = 8

            gguf_file = result.get("gguf_file", "")
            need_restart = (
                kv != self.cfg.get("kv_cache_type")
                or ngl != self.cfg.get("n_gpu_layers")
                or lctx != self.cfg.get("llama_ctx")
                or thr != self.cfg.get("n_threads")
                or gguf_file != self.cfg.get("gguf_file", "")
            )
            self.cfg.update(
                {
                    "temperature": self.cfg_temp,
                    "num_ctx": self.cfg_ctx,
                    "num_predict": self.cfg_num_predict,
                    "keep_alive": self.cfg_keep_alive,
                    "kv_cache_type": kv,
                    "n_gpu_layers": ngl,
                    "llama_ctx": lctx,
                    "n_threads": thr,
                    "gguf_file": gguf_file,
                }
            )
            save_config(self.cfg)

            content = (
                "FROM llama3.2:3b\n\n"
                f"PARAMETER temperature {self.cfg_temp}\n"
                f"PARAMETER num_ctx {self.cfg_ctx}\n\n"
                'SYSTEM """\n'
                f"{result['system']}\n"
                '"""\n'
            )
            (PRACTICE_DIR / "Modelfile").write_text(content, encoding="utf-8")
            self.call_from_thread(chat.write, "\n[b #ffd43b]── Сохранены настройки (demo_config.json + Modelfile) ──[/]")
            self.call_from_thread(
                chat.write,
                f"[dim]temp={self.cfg_temp} · ctx={self.cfg_ctx} · max_tok={self.cfg_num_predict} · cache={self.cfg_keep_alive} · kv={kv} · ngl={ngl}[/]",
            )
            if need_restart:
                self.call_from_thread(
                    chat.write,
                    "[#f5b041]Примечание:[/] kv_cache / n_gpu_layers / llama_ctx / threads применятся при перезапуске demo.sh / demo.bat.",
                )
            res = run_cmd(["ollama", "create", "custom-llama", "-f", "./Modelfile"], timeout=60)
            for ln in res.splitlines():
                if "layer" in ln or "success" in ln:
                    self.call_from_thread(chat.write, f"[#2ecc71]{rich_escape(ln)}[/]")
            self.call_from_thread(self._refresh_chat_title)
        finally:
            self._busy = False

    @work(thread=True)
    def action_show_modelfile(self) -> None:
        if self._busy:
            return
        self._busy = True
        chat = self.query_one("#chat-log", RichLog)
        try:
            mf = (PRACTICE_DIR / "Modelfile").read_text(encoding="utf-8").strip()
            self.call_from_thread(chat.write, "\n[b #ffd43b]── Modelfile (поверх llama3.2:3b) ──[/]")
            self.call_from_thread(chat.write, rich_escape(mf))
            res = run_cmd(["ollama", "create", "custom-llama", "-f", "./Modelfile"], timeout=60)
            for ln in res.splitlines():
                if "layer" in ln or "success" in ln:
                    self.call_from_thread(chat.write, f"[#2ecc71]{rich_escape(ln)}[/]")
        finally:
            self._busy = False

    @work(thread=True)
    def _show_ps(self) -> None:
        chat = self.query_one("#chat-log", RichLog)
        self.call_from_thread(chat.write, "\n[b #4ea1ff]$ ollama ps[/]")
        self.call_from_thread(chat.write, rich_escape(run_cmd(["ollama", "ps"])))

    @work(thread=True)
    def action_compare_models(self) -> None:
        if self._busy:
            return
        self._busy = True
        chat = self.query_one("#chat-log", RichLog)
        inp = self.query_one("#prompt-input", Input)
        prompt = inp.value.strip() or "Что такое RAG?"
        self.call_from_thread(setattr, inp, "value", "")
        try:
            self.call_from_thread(chat.write, f"\n[b #ffd43b]── Сравнение: «{rich_escape(prompt)}» ──[/]")
            r1 = ollama_stream(
                "llama3.2:3b", prompt,
                num_predict=self.cfg_num_predict, temperature=self.cfg_temp,
                num_ctx=self.cfg_ctx, keep_alive=self.cfg_keep_alive,
            )
            self.call_from_thread(self._update_ol_stats, r1)
            self.call_from_thread(chat.write, f"[b #2ecc71]llama3.2:3b:[/] {fmt_md(r1['text'])}")
            self.call_from_thread(chat.write, f"[dim]TTFT {r1['ttft']} с · {r1['ev_tps']} tok/s[/]")
            r2 = ollama_stream(
                "custom-llama", prompt,
                num_predict=self.cfg_num_predict, temperature=self.cfg_temp,
                num_ctx=self.cfg_ctx, keep_alive=self.cfg_keep_alive,
            )
            self.call_from_thread(self._update_ol_stats, r2)
            self.call_from_thread(chat.write, f"[b #a69ce6]custom-llama:[/] {fmt_md(r2['text'])}")
            self.call_from_thread(chat.write, f"[dim]TTFT {r2['ttft']} с · {r2['ev_tps']} tok/s[/]")
        except Exception as exc:
            self.call_from_thread(chat.write, f"[b #ff5c6c]Ошибка:[/] {rich_escape(str(exc))}")
        finally:
            self._busy = False

    @work(thread=True)
    def action_run_bench(self) -> None:
        if self._busy:
            return
        self._busy = True
        chat = self.query_one("#chat-log", RichLog)
        p = "Объясни разницу между prefill и decode в 3 коротких пунктах."
        try:
            self.call_from_thread(chat.write, "\n[b #ffd43b]── Стриминговый замер (~20-30 с) ──[/]")
            ol = ollama_stream(
                "llama3.2:3b", p,
                num_predict=min(self.cfg_num_predict if self.cfg_num_predict > 0 else 256, 256),
                temperature=self.cfg_temp, num_ctx=self.cfg_ctx, keep_alive=self.cfg_keep_alive,
            )
            self.call_from_thread(self._update_ol_stats, ol)
            ol_rss = rss_mb("ollama")
            self.call_from_thread(
                chat.write,
                f"[b #2ecc71]Ollama:[/]    TTFT {ol['ttft']} с · prefill {ol['pp_ms']} мс · {ol['ev_tps']} tok/s · {ol_rss:.0f} МиБ",
            )
            ll = llama_stream(
                p,
                max_tokens=min(self.cfg_num_predict if self.cfg_num_predict > 0 else 256, 256),
                temperature=self.cfg_temp,
            )
            self.call_from_thread(self._update_ll_stats, ll)
            ll_rss = rss_mb("llama_cpp.server")
            self.call_from_thread(
                chat.write,
                f"[b #4ea1ff]llama.cpp:[/] TTFT {ll['ttft']} с · {ll['ev_tps']} tok/s · {ll_rss:.0f} МиБ",
            )
        except Exception as exc:
            self.call_from_thread(chat.write, f"[b #ff5c6c]Ошибка:[/] {rich_escape(str(exc))}")
        finally:
            self._busy = False


if __name__ == "__main__":
    PlaygroundTUI().run()
