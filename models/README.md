# Папка для `.gguf`-моделей (`llama.cpp`)

Кладите сюда **любой `.gguf`-файл**, который хотите запускать через `llama.cpp` в `demo.sh` (Linux/macOS) или `demo.bat` (Windows).

## Как это работает
1. Скачайте модель в формате `.gguf` (например, с Hugging Face, квантование `Q4_K_M` оптимально по соотношению размер / качество для ноутбука).
2. Скопируйте файл прямо в эту папку `practice/models/`.
3. Запустите `../demo.sh` (или `../demo.bat`) - скрипт автоматически найдёт первый `.gguf`-файл (отсортированный по имени).
4. Если файлов несколько, имя нужного можно прописать в `../demo_config.json` в поле `"gguf_file"`:
   ```json
   {
     "gguf_file": "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
   }
   ```

## Пример подходящей модели для CPU / 16 ГБ RAM
- `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (~1.9 ГБ) - уже скачана по умолчанию.

## А где модели Ollama?
Ollama **не читает** файлы из этой папки напрямую - она хранит скачанные и собранные модели в своём системном каталоге:
- Linux / macOS: `~/.ollama/models/`
- Windows: `%USERPROFILE%\.ollama\models\`

Чтобы добавить модель в Ollama, выполните:
```bash
ollama pull llama3.2:3b
```
Чтобы собрать свою модель из `../Modelfile`:
```bash
ollama create custom-llama -f ../Modelfile
```
