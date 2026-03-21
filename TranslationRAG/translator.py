"""RAG-перевод документов с использованием Ollama LLM и ChromaDB."""
import os
import json

from langchain_ollama import ChatOllama
from langchain_chroma import Chroma

from config import (
    OLLAMA_BASE_URL, LLM_MODEL, GLOSSARY_PATH,
    LANG_NAMES, TOP_K,
)


def _load_glossary_dict() -> dict[str, str]:
    """Загружает словарь в виде dict для быстрого поиска."""
    if not os.path.exists(GLOSSARY_PATH):
        return {}
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)
    return {e["source"].lower(): e["translation"] for e in entries}


def _find_relevant_terms(text: str, glossary: dict[str, str], max_terms: int = 30) -> str:
    """Находит термины из словаря, встречающиеся в тексте."""
    text_lower = text.lower()
    found = []
    for term, translation in glossary.items():
        if term in text_lower:
            found.append(f"  {term} → {translation}")
        if len(found) >= max_terms:
            break
    return "\n".join(found) if found else ""


def _build_prompt(
    source_text: str,
    source_lang: str,
    target_lang: str,
    context_chunks: list[str],
    glossary_terms: str,
) -> str:
    """Формирует промпт для LLM."""
    src_name = LANG_NAMES[source_lang]
    tgt_name = LANG_NAMES[target_lang]

    context_block = "\n---\n".join(context_chunks) if context_chunks else "(no context found)"

    glossary_block = ""
    if glossary_terms:
        glossary_block = f"""
GLOSSARY (use these translations for the listed terms):
{glossary_terms}
"""

    return f"""You are a professional translator specializing in commercial and technical documents.
Translate the following text from {src_name} to {tgt_name}.

RULES:
- Preserve the original formatting and structure.
- Use the provided reference context and glossary for domain-specific terminology.
- If a term appears in the glossary, use the glossary translation.
- Do NOT add explanations or notes — output ONLY the translation.

REFERENCE CONTEXT (similar documents for terminology reference):
{context_block}
{glossary_block}
TEXT TO TRANSLATE:
{source_text}

TRANSLATION:"""


def _translate_chunk(
    chunk: str,
    source_lang: str,
    target_lang: str,
    vectorstore: Chroma,
    llm: ChatOllama,
    glossary: dict[str, str],
) -> str:
    """Переводит один фрагмент текста с RAG-контекстом."""
    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": TOP_K,
            "filter": {"lang": {"$in": [source_lang, target_lang, "multi"]}},
        }
    )
    relevant_docs = retriever.invoke(chunk[:500])

    # Ограничиваем суммарный размер контекста (~2000 символов),
    # чтобы промпт не раздувался и модель не тормозила
    context_chunks = []
    context_len = 0
    max_context = 2000
    for doc in relevant_docs:
        text = doc.page_content
        if context_len + len(text) > max_context:
            remaining = max_context - context_len
            if remaining > 100:
                context_chunks.append(text[:remaining])
            break
        context_chunks.append(text)
        context_len += len(text)

    glossary_terms = _find_relevant_terms(chunk, glossary, max_terms=15)
    prompt = _build_prompt(chunk, source_lang, target_lang, context_chunks, glossary_terms)

    response = llm.invoke(prompt)
    return response.content.strip()


def translate_text(
    text: str,
    source_lang: str,
    target_lang: str,
    vectorstore: Chroma,
) -> str:
    """
    Переводит текст с использованием RAG.
    Длинные тексты разбиваются на фрагменты и переводятся последовательно.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from config import TRANSLATE_CHUNK_SIZE, TRANSLATE_CHUNK_OVERLAP

    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
    )
    glossary = _load_glossary_dict()

    # Если текст короткий — переводим целиком
    if len(text) <= TRANSLATE_CHUNK_SIZE:
        return _translate_chunk(text, source_lang, target_lang, vectorstore, llm, glossary)

    # Разбиваем на фрагменты по абзацам / предложениям
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=TRANSLATE_CHUNK_SIZE,
        chunk_overlap=TRANSLATE_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_text(text)
    print(f"[INFO] Текст разбит на {len(chunks)} фрагментов для перевода")

    import time

    translated_parts = []
    total_time = 0
    for i, chunk in enumerate(chunks, 1):
        t0 = time.time()
        part = _translate_chunk(chunk, source_lang, target_lang, vectorstore, llm, glossary)
        dt = time.time() - t0
        total_time += dt
        avg = total_time / i
        eta = avg * (len(chunks) - i)
        print(f"[INFO] Фрагмент {i}/{len(chunks)} — {dt:.1f}s (ср. {avg:.1f}s/фр, ~{eta:.0f}s осталось)")
        translated_parts.append(part)

    print(f"[INFO] Перевод завершён за {total_time:.1f}s")

    return "\n\n".join(translated_parts)

