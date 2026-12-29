# OTUS Local Playground TUI

Интерактивный **TUI-стенд** и набор Python-скриптов для запуска, сравнения и профилирования локальных LLM через **Ollama** и **llama.cpp** (Linux / macOS / Windows).

---

## Что внутри

| Путь | Назначение |
|---|---|
| `demo.sh` / `demo.bat` | Запуск одним файлом (поднимает Ollama, `llama.cpp` и 3-панельный TUI) |
| `demo_tui.py` | Интерактивный интерфейс: живые логи `PREFILL`/`DECODE`/`TTFT`, чат, переключение моделей, `⚙ Настройки` |
| `Modelfile` | Рецепт кастомной модели `custom-llama` поверх `llama3.2:3b` |
| `models/` | Папка для ваших `.gguf`-моделей ([подробнее](models/README.md)) |
| `src/ollama.py` | Клиент Ollama (`/api/chat`) |
| `src/llama_cpp.py` | OpenAI-совместимый клиент `llama.cpp` (`/v1/chat/completions`) |
| `src/router.py` | Простой роутер: короткие запросы в Ollama, длинные (>200 символов) в `llama.cpp` |
| `src/bench.py` | Стриминговый бенчмарк (`TTFT`, `tok/s`, `RSS RAM`) |
| `deploy/ollama.service` | Пример `systemd`-юнита для деплоя Ollama на Linux |
| `results/summary.md` | Пример реальных замеров на CPU-ноутбуке |

---

## Быстрый старт

### 1. Требования
- **Python 3.11+** и [**uv**](https://docs.astral.sh/uv/) (для быстрого окружения и запуска TUI)
- [**Ollama**](https://ollama.com/download)
- Для `llama.cpp`: окружение `.venv` с `llama-cpp-python[server]`

### 2. Клонирование и установка

```bash
git clone https://github.com/dengabrielyan/local-llm-playground.git
cd local-llm-playground

# 1. Скачать модель для Ollama
ollama pull llama3.2:3b

# 2. Создать виртуальное окружение и поставить llama-cpp-python с сервером
uv sync

# 3. Скачать GGUF-модель для llama.cpp в папку models/
uv tool install "huggingface_hub[cli]"
hf download unsloth/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf --local-dir ./models
```

### 3. Запуск интерактивного стенда

- **Linux / macOS:**
  ```bash
  chmod +x demo.sh
  ./demo.sh
  ```
- **Windows:**
  Двойной клик по `demo.bat` (или запуск из терминала: `demo.bat`).

Скрипт сам поднимет Ollama (`:11434`), `llama.cpp` (`:8080`, если в `models/` есть `.gguf`), создаст `custom-llama` из `Modelfile` и откроет 3-панельный TUI:
- **Слева:** метрики Ollama (`TTFT`, `Prefill`, `Decode tok/s`, попадания в `prompt cache`) и отфильтрованные логи.
- **Справа сверху:** статус `llama.cpp`, потребление RAM и логи сервера.
- **Справа снизу:** чат, переключение моделей, кнопки `Modelfile`, `⚙ Настройки`, `Сравнить 2`, `Замер`, `ollama ps`, `Очистить`.

---

## Куда закидывать свои `.gguf`-модели

Подробная памятка - в [`models/README.md`](models/README.md).

Коротко:
1. Положите **любой `.gguf`-файл** в папку `models/` (например, `Qwen2.5-3B-Instruct-Q4_K_M.gguf`).
2. `demo.sh` / `demo.bat` найдут его автоматически при запуске.
3. Если `.gguf`-файлов несколько, `llama.cpp` все равно загружает **один** файл за запуск (чтобы не съесть всю RAM) - выберите нужный в **`⚙ Настройки` -> `Файл GGUF (models/)`** или в `demo_config.json` (`"gguf_file"`).
4. Все модели, скачанные в **Ollama** (`ollama pull qwen2.5:3b` и т.д.), **появляются кнопками автоматически** в строке `Модель:` при запуске TUI.

> **Важно про Ollama:** модели Ollama хранятся **не** в `models/`, а в системном каталоге:
> - Linux / macOS: `~/.ollama/models/` (рецепт `custom-llama` лежит в `Modelfile`, а собранная модель - в `~/.ollama/models/manifests-v2/ollama.com/library/custom-llama/latest`, веса переиспользуются без дублирования)
> - Windows: `%USERPROFILE%\.ollama\models\`

---

## Настройки (`⚙ Настройки` или `Ctrl+S`)

Окно разделено на две группы, а кнопки `Отмена` и `Сохранить и пересобрать` всегда закреплены снизу:

### Применяется сразу (без перезапуска)
| Параметр | Что делает |
|---|---|
| `Температура` | `0.0` - строгий детерминированный ответ, `0.7-1.0+` - креативнее |
| `num_ctx` | Контекстное окно Ollama (сколько токенов модель удерживает) |
| `max_tok` | Максимум токенов ответа (`512..1024`, или `-1` без обрезки) |
| `keep_alive` | Сколько держать веса модели в RAM (`5m`, `30m`, `0` = выгружать сразу) |

### Применяется при перезапуске `demo.sh` / `demo.bat`
| Параметр | Что делает |
|---|---|
| `kv_cache` | Сжатие KV-кэша Ollama (`OLLAMA_KV_CACHE_TYPE`: `f16` / `q8_0` / `q4_0`) |
| `n_gpu_layers` | Сколько слоев грузить на GPU (`0` = только CPU, `-1` = все в VRAM) |
| `llama_ctx` | Размер контекста `llama.cpp` (на 15 ГБ RAM оптимально `1024-2048`) |
| `n_threads` | Количество потоков CPU для `llama.cpp` |
| `gguf_file` | Какой `.gguf` из `models/` загружать (пусто = первый найденный) |

### Про кэш (3 разных механизма)
- **`keep_alive`** (`5m` / `0`) - сколько **веса модели** живут в RAM между запросами.
- **`kv_cache`** (`f16` / `q8_0` / `q4_0`) - **точность/сжатие** KV-кэша (экономит RAM).
- **`кэш X/Y` в строке метрик чата** - **prompt prefix cache** (`prompt_eval_cached_count / prompt_eval_count`): сколько токенов промпта движок переиспользовал без повторного `prefill`. Чтобы получить промах кэша, измените начало промпта / `SYSTEM` или поставьте `keep_alive = 0`.

### Куда что сохраняется
- **`demo_config.json`** (создается локально, не коммитится) - хранит **все** параметры выше.
- **`Modelfile`** - хранит только рецепт Ollama (`FROM`, `temperature`, `num_ctx`, `SYSTEM`).

---

## Горячие клавиши

| Клавиша | Действие |
|---|---|
| `1`-`4` | Переключить модель (первые 4 кнопки в строке `Модель:`) |
| `Ctrl+S` | Открыть `⚙ Настройки` и редактор `SYSTEM` (5 пресетов) |
| `Ctrl+M` | Показать и пересобрать `Modelfile` |
| `Ctrl+B` | Стриминговый замер скорости обоих движков |
| `Ctrl+L` | Очистить чат |
| `Esc` | Закрыть окно настроек |
| `Q` | Выйти и остановить запущенные фоновые серверы |

---

## Запуск скриптов вручную (без TUI)

```bash
# Клиент Ollama (свой API)
.venv/bin/python src/ollama.py

# Клиент llama.cpp (OpenAI-совместимый API)
.venv/bin/python src/llama_cpp.py

# Роутер: короткий запрос -> Ollama, длинный (>200 символов) -> llama.cpp
.venv/bin/python src/router.py

# Стриминговый бенчмарк (TTFT, tok/s, RSS)
.venv/bin/python src/bench.py
```

### Работа с `Modelfile`

```bash
# Создать или пересобрать custom-llama после правки Modelfile
ollama create custom-llama -f ./Modelfile

# Проверить список моделей и текущий рецепт внутри Ollama
ollama list
ollama show custom-llama --modelfile
```

---

## Ориентиры скорости (CPU-only)

Замеры из [`results/summary.md`](results/summary.md) на ноутбуке без GPU (`Intel Core i5-13420H`, 12 потоков, `15 GiB RAM`, модель `Llama-3.2-3B-Instruct Q4_K_M`):

| Движок | Контекст | Запрос | TTFT | Скорость | RSS RAM |
|---|---|---|---|---|---|
| Ollama `v0.40.26` | `4096` | Короткий (холодный) | `6.12 с` | `13.92 tok/s` | `2.50 ГиБ` |
| Ollama `v0.40.26` | `4096` | Средний (теплый) | `0.59 с` | `15.03 tok/s` | `2.51 ГиБ` |
| `llama-cpp-python 0.3.35` | `2048` | Короткий | `2.18 с` | `4.96 tok/s` | `3.59 ГиБ` |
| `llama-cpp-python 0.3.35` | `2048` | Средний | `1.66 с` | `4.99 tok/s` | `3.63 ГиБ` |

---

## Деплой Ollama как systemd-сервис (Linux)

```bash
sudo useradd -r -s /bin/false -m -d /usr/share/ollama ollama
sudo mkdir -p /usr/share/ollama/.ollama/models
sudo chown -R ollama:ollama /usr/share/ollama

sudo cp deploy/ollama.service /etc/systemd/system/ollama.service
sudo systemctl daemon-reload
sudo systemctl enable --now ollama

sudo systemctl status ollama
journalctl -u ollama -f
```

---

## Благодарности

Базовые скрипты (`src/ollama.py`, `src/llama_cpp.py`, `src/router.py`, `deploy/ollama.service`) основаны на репозитории [NickOsipov/otus-local-inference](https://github.com/NickOsipov/otus-local-inference).
