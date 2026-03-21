"""Конфигурация системы перевода."""
import os

# Пути
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SELECTED_DIR = os.path.join(BASE_DIR, "selected")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
GLOSSARY_PATH = os.path.join(BASE_DIR, "..", "GlossariesProcessor", "translation_dictionary.json")

# Языковые папки внутри selected/
LANG_DIRS = {
    "eng": os.path.join(SELECTED_DIR, "eng"),
    "rus": os.path.join(SELECTED_DIR, "rus"),
    "kaz": os.path.join(SELECTED_DIR, "kaz"),
}

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"

# RAG параметры
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3

# Поддерживаемые направления перевода
SUPPORTED_DIRECTIONS = {
    "rus-eng", "eng-rus",
    "rus-kaz", "kaz-rus",
    "eng-kaz", "kaz-eng",
}

# Максимальный размер фрагмента для перевода (в символах).
# ~2000 символов ≈ ~500-700 токенов, оставляя запас для промпта и контекста.
TRANSLATE_CHUNK_SIZE = 2000
TRANSLATE_CHUNK_OVERLAP = 200

LANG_NAMES = {
    "rus": "Russian",
    "eng": "English",
    "kaz": "Kazakh",
}
