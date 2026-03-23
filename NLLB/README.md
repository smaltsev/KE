conda activate nllb

# NLLB Translation Service

Сервис машинного перевода русский ↔ английский ↔ казахский на базе [NLLB-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), оптимизированный для работы на GPU с 6 ГБ VRAM.

## Как это работает

```
Исходный текст
     │
     ▼
┌─────────────────────┐
│  Поиск терминов      │  Aho-Corasick по словарю (~100k записей)
│  Замена на TERM0001  │  плейсхолдеры вместо терминов
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  NLLB перевод        │  CTranslate2, int8_float16, чистый текст
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Восстановление      │  TERM0001 → перевод термина
│  терминов            │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  LLM рефайнмент     │  (опционально) Ollama / OpenAI API
│  + RAG контекст      │  правит стиль, терминологию, грамматику
└─────────┬───────────┘
          ▼
     Результат
```

Словарные термины заменяются плейсхолдерами **до** перевода, чтобы NLLB не искажала специализированную терминологию. После перевода плейсхолдеры заменяются правильными переводами из словаря.

LLM-рефайнмент — отдельный этап, который можно включить/выключить. Если GPU занят NLLB, LLM можно запустить через внешний API.

## Требования

- Python 3.10+
- CUDA-совместимый GPU (6 ГБ VRAM достаточно)
- [antiword](https://en.wikipedia.org/wiki/Antiword) — для извлечения текста из `.doc` файлов (опционально)
- [Ollama](https://ollama.com/) — если нужен LLM-рефайнмент локально (опционально)

## Установка

```bash
pip install -r requirements.txt
```

Для GPU-версии FAISS (опционально, быстрее на больших индексах):
```bash
pip install faiss-gpu
```

### Скачивание модели NLLB

Конвертация в CTranslate2 формат:
```bash
pip install ctranslate2
ct2-nllb-converter facebook/nllb-200-distilled-600M --output_dir nllb_ct2 --quantization int8_float16
```

## Подготовка данных

Все команды выполняются из папки `NLLB/`.

### 1. Словарь

Генерирует `dict.json` из `translation_dictionary.json` — чистит шум, дубликаты, слишком длинные записи:

```bash
python prepare_dict.py
```

### 2. Тексты для RAG

Извлекает текст из `.docx`, `.doc`, `.rtf` файлов в папке `selected/` и записывает в `docs.txt`:

```bash
python prepare_docs.py
```

### 3. FAISS индекс

Строит векторный индекс по `docs.txt` для поиска релевантного контекста:

```bash
python build_faiss_index.py
```

## Запуск

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Или через Docker:
```bash
docker build -t nllb-service .
docker run --gpus all -p 8000:8000 -v ./nllb_ct2:/app/nllb_ct2 -v ./dict.json:/app/dict.json -v ./docs.txt:/app/docs.txt -v ./index.faiss:/app/index.faiss nllb-service
```

## API

### POST /translate

```bash
curl -X POST http://localhost:8000/translate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Договор купли-продажи нефтепродуктов",
    "src_lang": "rus_Cyrl",
    "tgt_lang": "eng_Latn"
  }'
```

Ответ:
```json
{
  "translation": "Contract for the sale of petroleum products",
  "request_id": "a1b2c3d4-..."
}
```

### GET /health

```bash
curl http://localhost:8000/health
```

Возвращает статус сервиса, количество терминов в словаре, размер FAISS индекса, статус RAG.

## Коды языков NLLB

| Язык       | Код          |
|------------|--------------|
| Русский    | `rus_Cyrl`   |
| Английский | `eng_Latn`   |
| Казахский  | `kaz_Cyrl`   |

Полный список: [NLLB language codes](https://github.com/facebookresearch/flores/blob/main/flores200/README.md#languages-in-flores-200)

## Конфигурация

Всё настраивается через `config.yaml`:

```yaml
nllb:
  model_path: "nllb_ct2"
  device: "cuda"
  compute_type: "int8_float16"
  batch_size: 8

embeddings:
  device: "cpu"          # CPU чтобы не конфликтовать с NLLB за GPU
  top_k: 3

rag:
  enabled: false         # включить LLM-рефайнмент
  provider: "ollama"     # "ollama" или "openai"
  ollama:
    model: "qwen2.5:3b"
  openai:
    api_key: ""          # или переменная OPENAI_API_KEY
    model: "gpt-4o-mini"
```

### Когда включать RAG

- `rag.enabled: false` — только NLLB + словарь. Быстро, хватает для большинства задач.
- `rag.enabled: true, provider: ollama` — локальная LLM дополнительно правит перевод. Требует свободную VRAM или отдельный GPU.
- `rag.enabled: true, provider: openai` — рефайнмент через внешний API. Не нагружает локальный GPU, но требует интернет и API-ключ.

## Структура проекта

```
NLLB/
├── app.py                      # FastAPI сервис
├── config.yaml                 # конфигурация
├── prepare_dict.py             # подготовка словаря
├── prepare_docs.py             # извлечение текстов из документов
├── build_faiss_index.py        # построение FAISS индекса
├── requirements.txt            # зависимости
├── Dockerfile
├── translation_dictionary.json # исходный словарь (~100k записей)
└── selected/                   # примеры документов
    ├── eng/
    ├── rus/
    └── kaz/
```
