# NLLB Translation Service

Сервис машинного перевода русский ↔ английский ↔ казахский на базе [NLLB-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), оптимизированный для работы на GPU с 6 ГБ VRAM.

## Архитектура

```
Исходный текст
     │
     ▼
┌─────────────────────┐
│  NLLB перевод        │  CTranslate2, int8, batch-режим
│  (чистый текст)      │  без плейсхолдеров, без промптов
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Поиск терминов      │  Aho-Corasick по словарю (~100k записей)
│  + RAG контекст      │  FAISS + sentence-transformers
└─────────┬───────────┘
          ▼
┌─────────────────────────────────────────┐
│  Tiered LLM рефайнмент (опционально)    │
│                                         │
│  classify_segment() решает:             │
│    skip   — короткий текст, нет терминов│
│    ollama — средняя сложность           │
│    openai — казахский / много терминов   │
└─────────┬───────────────────────────────┘
          ▼
     Результат
```

NLLB всегда получает чистый текст. Словарные термины и RAG-контекст используются только как подсказки для LLM на этапе рефайнмента.

## Эндпоинты

| Метод | URL | Описание |
|-------|-----|----------|
| POST | `/translate` | Быстрый перевод (только NLLB) |
| POST | `/translate/refined` | NLLB + LLM рефайнмент |
| POST | `/translate/document` | Перевод документа (.txt, .docx, .rtf) |
| POST | `/translate/text` | Перевод длинного текста (JSON) |
| GET  | `/health` | Статус сервиса |

## Требования

- Python 3.10+
- CUDA-совместимый GPU (6 ГБ VRAM достаточно)
- [Ollama](https://ollama.com/) — для локального LLM-рефайнмента (опционально)

## Установка

```bash
conda activate nllb
pip install -r requirements.txt
```

### Конвертация модели NLLB

```bash
ct2-transformers-converter --model facebook/nllb-200-distilled-600M --output_dir nllb_ct2 --quantization int8
```

## Подготовка данных

```bash
python prepare_dict.py       # dict.json из translation_dictionary.json
python prepare_docs.py       # docs.txt из документов в selected/
python build_faiss_index.py  # index.faiss из docs.txt
```

## Запуск

```bash
uvicorn app:app --host 0.0.0.0 --port 9000
```

Docker:
```bash
docker build -t nllb-service .
docker run --gpus all -p 9000:9000 nllb-service
```

## Примеры

### Быстрый перевод (NLLB)

```bash
curl -X POST http://localhost:9000/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Договор купли-продажи", "src_lang": "rus_Cyrl", "tgt_lang": "eng_Latn"}'
```

### Перевод с рефайнментом

```bash
curl -X POST http://localhost:9000/translate/refined \
  -H "Content-Type: application/json" \
  -d '{"text": "Договор купли-продажи", "src_lang": "rus_Cyrl", "tgt_lang": "eng_Latn"}'
```

### Перевод документа

```bash
curl -X POST http://localhost:9000/translate/document \
  -F "file=@document.docx" \
  -F "src_lang=rus_Cyrl" \
  -F "tgt_lang=eng_Latn" \
  -F "refine=true"
```

## Коды языков

| Язык       | Код          |
|------------|--------------|
| Русский    | `rus_Cyrl`   |
| Английский | `eng_Latn`   |
| Казахский  | `kaz_Cyrl`   |

## Конфигурация (config.yaml)

```yaml
nllb:
  model_path: "nllb_ct2"
  device: "cuda"
  compute_type: "int8"       # int8 для RTX 2060 (cuBLAS не нужен)
  batch_size: 8

embeddings:
  device: "cpu"              # CPU чтобы не конфликтовать с NLLB за GPU

rag:
  enabled: true              # включить LLM-рефайнмент
  tiers:
    skip_max_chars: 60       # короткие сегменты без терминов → пропуск
    ollama_max_terms: 3      # ≤3 терминов, не казахский → ollama; иначе → openai
  ollama:
    model: "qwen2.5:3b"
  openai:
    base_url: "https://api.proxyapi.ru/openai/v1"
    model: "gpt-5.4"
```

### Логика выбора LLM (tiered refinement)

| Условие | Tier | Стоимость |
|---------|------|-----------|
| Короткий текст (≤60 символов), нет терминов | `skip` | Бесплатно |
| Казахский язык (src или tgt) | `openai` | $$$ |
| Много терминов (>3) | `openai` | $$$ |
| Всё остальное | `ollama` | Бесплатно (локально) |

## Тестирование

```bash
python test_service.py                    # тест эндпоинтов /translate и /translate/refined
python test_documents.py                  # тест перевода документов (NLLB only)
python test_documents.py --refine         # с LLM рефайнментом
python test_documents.py --file path.docx # конкретный файл
python test_documents.py --max 5          # до 5 файлов на язык
```

## Структура проекта

```
NLLB/
├── app.py                      # FastAPI сервис
├── config.yaml                 # конфигурация
├── prepare_dict.py             # подготовка словаря
├── prepare_docs.py             # извлечение текстов из документов
├── build_faiss_index.py        # построение FAISS индекса
├── test_service.py             # тест эндпоинтов
├── test_documents.py           # тест перевода документов
├── requirements.txt            # зависимости
├── Dockerfile
├── translation_dictionary.json # исходный словарь
└── selected/                   # примеры документов
    ├── eng/
    ├── rus/
    └── kaz/
```
