"""Индексация документов из папки selected/ в ChromaDB."""
import os
import json
import hashlib

from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import (
    LANG_DIRS, CHROMA_DIR, GLOSSARY_PATH,
    OLLAMA_BASE_URL, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
)


def _read_docx(path: str) -> str:
    """Читает текст из .doc/.docx файла."""
    doc = DocxDocument(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _read_file(path: str) -> str:
    """Читает текстовый или docx файл."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".docx", ".doc"):
        return _read_docx(path)
    elif ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def _compute_corpus_hash(lang_dirs: dict) -> str:
    """Вычисляет хеш корпуса по именам и размерам файлов для проверки актуальности индекса."""
    entries = []
    for lang, dir_path in sorted(lang_dirs.items()):
        if not os.path.isdir(dir_path):
            continue
        for fname in sorted(os.listdir(dir_path)):
            fpath = os.path.join(dir_path, fname)
            if os.path.isfile(fpath):
                entries.append(f"{lang}/{fname}:{os.path.getsize(fpath)}")
    return hashlib.md5("|".join(entries).encode()).hexdigest()


def _load_glossary() -> list[Document]:
    """Загружает словарь как документы для индексации (только для RAG-поиска)."""
    if not os.path.exists(GLOSSARY_PATH):
        print(f"[WARN] Словарь не найден: {GLOSSARY_PATH}")
        return []

    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)

    # Словарь используется напрямую при переводе (_find_relevant_terms),
    # поэтому в векторную базу кладём только компактные батчи для RAG-контекста.
    # Ограничиваем каждый батч ~500 символами чтобы не превысить контекст эмбеддинга.
    docs = []
    current_lines = []
    current_len = 0
    for e in entries:
        line = f"{e['source']} — {e['translation']}"
        if current_len + len(line) > 500 and current_lines:
            docs.append(Document(
                page_content="\n".join(current_lines),
                metadata={"source": "glossary", "lang": "multi", "type": "glossary"},
            ))
            current_lines = []
            current_len = 0
        current_lines.append(line)
        current_len += len(line) + 1
    if current_lines:
        docs.append(Document(
            page_content="\n".join(current_lines),
            metadata={"source": "glossary", "lang": "multi", "type": "glossary"},
        ))

    print(f"[INFO] Загружено {len(docs)} фрагментов словаря ({len(entries)} терминов)")
    return docs


def _load_documents() -> list[Document]:
    """Загружает все документы из языковых папок."""
    docs = []
    for lang, dir_path in LANG_DIRS.items():
        if not os.path.isdir(dir_path):
            print(f"[WARN] Папка не найдена: {dir_path}")
            continue
        for fname in os.listdir(dir_path):
            fpath = os.path.join(dir_path, fname)
            text = _read_file(fpath)
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": fname, "lang": lang, "type": "document"},
                ))
    print(f"[INFO] Загружено {len(docs)} документов из корпуса")
    return docs


def get_or_create_vectorstore() -> Chroma:
    """
    Возвращает векторное хранилище.
    Если индекс уже существует и корпус не изменился — переиспользует.
    Иначе — создает заново.
    """
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    hash_file = os.path.join(CHROMA_DIR, ".corpus_hash")
    current_hash = _compute_corpus_hash(LANG_DIRS)

    # Проверяем, можно ли переиспользовать существующую базу
    if os.path.isdir(CHROMA_DIR) and os.path.exists(hash_file):
        with open(hash_file, "r") as f:
            saved_hash = f.read().strip()
        if saved_hash == current_hash:
            print("[INFO] Векторная база актуальна, переиспользуем.")
            return Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=embeddings,
            )
        else:
            print("[INFO] Корпус изменился, переиндексация...")

    # Загружаем и индексируем
    raw_docs = _load_documents()
    glossary_docs = _load_glossary()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(raw_docs)
    all_docs = chunks + glossary_docs  # словарь уже разбит на батчи

    print(f"[INFO] Индексация {len(all_docs)} фрагментов...")

    # Индексируем батчами, чтобы не перегружать Ollama эмбеддингами
    import time
    EMBED_BATCH = 50
    total_batches = (len(all_docs) - 1) // EMBED_BATCH + 1
    start_time = time.time()
    vectorstore = None
    for i in range(0, len(all_docs), EMBED_BATCH):
        batch = all_docs[i:i + EMBED_BATCH]
        batch_num = i // EMBED_BATCH + 1
        done_pct = int(batch_num / total_batches * 100)
        elapsed = time.time() - start_time
        eta = (elapsed / batch_num * (total_batches - batch_num)) if batch_num > 1 else 0
        print(f"\r[INFO] Индексация: {done_pct:3d}% | батч {batch_num}/{total_batches} | {elapsed:.0f}s / ~{eta:.0f}s осталось", end="", flush=True)
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_DIR,
            )
        else:
            vectorstore.add_documents(batch)

    print(f"\n[INFO] Индексация завершена за {time.time() - start_time:.1f}s ({len(all_docs)} фрагментов).")
    os.makedirs(CHROMA_DIR, exist_ok=True)
    with open(hash_file, "w") as f:
        f.write(current_hash)

    print("[INFO] Индексация завершена.")
    return vectorstore
