"""Конфигурация системы перевода."""
import os

# Пути
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SELECTED_DIR = os.path.join(BASE_DIR, "selected")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
PROMPT_PATH = os.path.join(BASE_DIR, "prompt.txt")
GLOSSARY_PATH = os.path.join(BASE_DIR, "..", "GlossariesProcessor", "translation_dictionary.json")

# Языковые папки внутри selected/
LANG_DIRS = {
    "eng": os.path.join(SELECTED_DIR, "eng"),
    "rus": os.path.join(SELECTED_DIR, "rus"),
    "kaz": os.path.join(SELECTED_DIR, "kaz"),
}

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
#LLM_MODEL = "qwen2.5:7b"  # 8s/ph english/chinese remain
#LLM_MODEL = "qwen3.5:4b"  # ppc takes too long !!!output 0 chars!!!
LLM_MODEL = "qwen3:4b"  # 
EMBED_MODEL = "nomic-embed-text"

# RAG параметры
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 2

# Поддерживаемые направления перевода
SUPPORTED_DIRECTIONS = {
    "rus-eng", "eng-rus",
    "rus-kaz", "kaz-rus",
    "eng-kaz", "kaz-eng",
}

# Максимальный размер фрагмента для перевода (в символах).
# ~300 символов ≈ 1-2 предложения
TRANSLATE_CHUNK_SIZE = 300
TRANSLATE_CHUNK_OVERLAP = 0

LANG_NAMES = {
    "rus": "Russian",
    "eng": "English",
    "kaz": "Kazakh",
}
