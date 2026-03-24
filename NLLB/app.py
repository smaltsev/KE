"""
NLLB Translation Service with optional LLM-based RAG refinement.

Pipeline:
  1. NLLB translates the original text as-is (clean input, best quality)
  2. Dictionary terms found in source text via Aho-Corasick
  3. (Optional) LLM refines translation using dictionary hints + RAG context

Endpoints:
  POST /translate         — fast NLLB-only translation
  POST /translate/refined — NLLB + LLM refinement (requires rag.enabled=true)
  GET  /health            — service status
"""
import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from time import monotonic

import ahocorasick
import faiss
import numpy as np
import torch
import yaml
import ctranslate2
import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

# ================= CONFIG =================

def load_config(path: str = None) -> dict:
    p = path or os.environ.get("CONFIG_PATH", "config.yaml")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

CFG = load_config()

logging.basicConfig(
    level=getattr(logging, CFG.get("logging", {}).get("level", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("nllb-service")

# ================= NLLB =================

ncfg = CFG["nllb"]
translator = ctranslate2.Translator(
    ncfg["model_path"],
    device=ncfg["device"],
    compute_type=ncfg["compute_type"],
)
nllb_tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
log.info("NLLB model loaded on %s (%s)", ncfg["device"], ncfg["compute_type"])

# ================= EMBEDDINGS (for RAG) =================

ecfg = CFG["embeddings"]
embed_device = ecfg.get("device", "cpu")
embed_tokenizer = AutoTokenizer.from_pretrained(ecfg["model_name"])
embed_model = AutoModel.from_pretrained(ecfg["model_name"]).to(embed_device)
embed_model.eval()


def embed(texts: list[str]) -> np.ndarray:
    inputs = embed_tokenizer(
        texts, padding=True, truncation=True,
        max_length=512, return_tensors="pt"
    ).to(embed_device)
    with torch.no_grad():
        outputs = embed_model(**inputs)
    emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
    faiss.normalize_L2(emb)
    return emb


# ================= FAISS =================

faiss_index = faiss.read_index(ecfg["faiss_index_path"])
with open(ecfg["docs_path"], "r", encoding="utf-8") as f:
    DOCS = [line.strip() for line in f if line.strip()]
log.info("FAISS index loaded: %d vectors, %d docs", faiss_index.ntotal, len(DOCS))


def retrieve(text: str, top_k: int = None) -> list[str]:
    k = top_k or ecfg.get("top_k", 3)
    vec = embed([text])
    D, I = faiss_index.search(vec, k)
    return [DOCS[i] for i in I[0] if 0 <= i < len(DOCS)]

# ================= DICTIONARY (Aho-Corasick for term lookup) =================

MIN_TERM_LENGTH = 3

dcfg = CFG["dictionary"]
with open(dcfg["dict_path"], "r", encoding="utf-8") as f:
    raw_dictionary = json.load(f)

dictionary = {k: v for k, v in raw_dictionary.items() if len(k) >= MIN_TERM_LENGTH}
log.info("Dictionary loaded: %d terms", len(dictionary))

automaton = ahocorasick.Automaton()
for k, v in dictionary.items():
    automaton.add_word(k.lower(), (k, v))
automaton.make_automaton()


def _is_word_boundary(text: str, start: int, end: int) -> bool:
    if start > 0 and text[start - 1].isalnum():
        return False
    if end < len(text) - 1 and text[end + 1].isalnum():
        return False
    return True


def find_terms(text: str) -> list[tuple[str, str]]:
    """Find dictionary terms in source text. Returns [(term, translation), ...]."""
    text_lower = text.lower()
    matches = []
    for end_idx, (src, tgt) in automaton.iter(text_lower):
        start_idx = end_idx - len(src) + 1
        if _is_word_boundary(text_lower, start_idx, end_idx):
            matches.append((start_idx, end_idx, src, tgt))
    # non-overlapping, prefer longest
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    filtered = []
    last_end = -1
    for start, end, src, tgt in matches:
        if start > last_end:
            filtered.append((src, tgt))
            last_end = end
    return filtered

# ================= LLM REFINEMENT =================

rcfg = CFG.get("rag", {})
RAG_ENABLED = rcfg.get("enabled", False)

LANG_NAMES = {
    "rus_Cyrl": "Russian",
    "eng_Latn": "English",
    "kaz_Cyrl": "Kazakh",
}

# ---- Tiered refinement thresholds (from config or defaults) ----
_tier_cfg = rcfg.get("tiers", {})
# Segments shorter than this → skip LLM entirely
TIER_SKIP_MAX_CHARS = _tier_cfg.get("skip_max_chars", 60)
# Segments with fewer terms than this AND no kazakh → ollama
TIER_OLLAMA_MAX_TERMS = _tier_cfg.get("ollama_max_terms", 3)
# Everything else (many terms, kazakh involved, long complex text) → openai


def classify_segment(
    source: str, translation: str,
    src_lang: str, tgt_lang: str,
    terms: list[tuple[str, str]],
) -> str:
    """Decide which LLM tier to use for refinement.
    Returns: 'skip', 'ollama', or 'openai'."""
    src_len = len(source.strip())
    term_count = len(terms)
    involves_kazakh = "kaz" in src_lang or "kaz" in tgt_lang

    # Very short, simple segments — NLLB is enough
    if src_len <= TIER_SKIP_MAX_CHARS and term_count == 0:
        return "skip"

    # Kazakh involved — local models are bad at it, use openai
    if involves_kazakh:
        return "openai"

    # Many domain terms — needs strong model
    if term_count > TIER_OLLAMA_MAX_TERMS:
        return "openai"

    # Medium complexity — ollama is fine
    return "ollama"


REFINE_PROMPT_TPL = """You are a professional translation post-editor for {src_name}-to-{tgt_name} translations.

Below is a source text, its machine translation, a terminology glossary, and reference context from the domain.
Your task: improve the machine translation using the glossary and context where appropriate.
- Fix terminology to match the glossary when it improves accuracy
- Fix grammar and style
- Keep the original meaning
- Do NOT add explanations — output ONLY the improved translation

Source ({src_name}):
{source}

Machine translation ({tgt_name}):
{translation}

Terminology glossary (term → suggested translation):
{terms}

Domain reference context:
{context}

Improved translation ({tgt_name}):"""


def _build_refine_prompt(
    source: str, translation: str,
    src_lang: str, tgt_lang: str,
    terms: list[tuple[str, str]], context: list[str],
) -> str:
    src_name = LANG_NAMES.get(src_lang, src_lang)
    tgt_name = LANG_NAMES.get(tgt_lang, tgt_lang)
    terms_block = "\n".join(f"  {s} → {t}" for s, t in terms) if terms else "(none)"
    ctx_block = "\n".join(f"  - {c[:300]}" for c in context) if context else "(none)"
    return REFINE_PROMPT_TPL.format(
        src_name=src_name, tgt_name=tgt_name,
        source=source, translation=translation,
        context=ctx_block, terms=terms_block,
    )


async def refine_with_llm(
    source: str, translation: str,
    src_lang: str, tgt_lang: str,
    terms: list[tuple[str, str]], context: list[str],
    tier_override: str = None,
) -> str:
    """Refine translation using the appropriate LLM tier.
    tier_override: force a specific tier ('skip', 'ollama', 'openai')."""
    tier = tier_override or classify_segment(source, translation, src_lang, tgt_lang, terms)

    if tier == "skip":
        return translation

    prompt = _build_refine_prompt(source, translation, src_lang, tgt_lang, terms, context)

    try:
        if tier == "ollama":
            result = await _call_ollama(prompt)
        elif tier == "openai":
            result = await _call_openai(prompt)
        else:
            return translation
        log.debug("Refined via %s (%d chars → %d chars)", tier, len(translation), len(result))
        return result
    except Exception as e:
        log.error("LLM refinement (%s) failed: %s", tier, e)
        return translation


async def _call_ollama(prompt: str) -> str:
    ocfg = rcfg.get("ollama", {})
    url = ocfg.get("base_url", "http://localhost:11434")
    model = ocfg.get("model", "qwen2.5:3b")
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()


async def _call_openai(prompt: str) -> str:
    ocfg = rcfg.get("openai", {})
    url = ocfg.get("base_url", "https://api.openai.com/v1")
    api_key = ocfg.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
    model = ocfg.get("model", "gpt-4o-mini")
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            f"{url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

# ================= TRANSLATION PIPELINE =================

def _clean_nllb_output(text: str, tgt_lang: str) -> str:
    """Remove language prefix, <unk>, and other NLLB artifacts."""
    text = text.strip()
    if text.startswith(tgt_lang):
        text = text[len(tgt_lang):].strip()
    text = text.replace("<unk>", "").replace("</s>", "").replace("<s>", "")
    return text.strip()


def _dedup_repetitions(text: str) -> str:
    """Remove excessive consecutive repetitions of words/phrases (NLLB hallucination artifact).
    Handles both exact repeats and fuzzy near-repeats."""
    import re as _re2

    # 1. Exact word repeats: "СОГЛАСОВАНИЕ СОГЛАСОВАНИЕ СОГЛАСОВАНИЕ" → "СОГЛАСОВАНИЕ"
    text = _re2.sub(r'\b(\w{3,})(?:\s+\1){2,}\b', r'\1', text)

    # 2. Exact phrase repeats (3-15 words repeated 3+ times)
    text = _re2.sub(r'((?:\S+\s+){3,15}?)(?:\1){2,}', r'\1', text)

    # 3. Fuzzy near-repeats: split into words, detect runs of similar words
    words = text.split()
    if len(words) > 5:
        cleaned_words = [words[0]]
        repeat_count = 0
        for i in range(1, len(words)):
            prev = cleaned_words[-1] if cleaned_words else ""
            curr = words[i]
            # Check if current word is a fuzzy repeat of previous
            # (same first 4 chars and similar length = likely NLLB stutter)
            if (len(prev) >= 4 and len(curr) >= 4
                    and prev[:4].lower() == curr[:4].lower()
                    and abs(len(prev) - len(curr)) <= 3):
                repeat_count += 1
                if repeat_count < 2:  # allow 1 near-repeat
                    cleaned_words.append(curr)
            else:
                repeat_count = 0
                cleaned_words.append(curr)
        text = " ".join(cleaned_words)

    return text.strip()


def _preprocess_for_nllb(text: str) -> str:
    """Preprocess text before sending to NLLB.
    - Convert ALL CAPS segments to Title Case (NLLB transliterates uppercase instead of translating)
    - Normalize whitespace
    """
    import re as _re2

    def _fix_caps(match):
        s = match.group(0)
        # Don't touch short abbreviations (2-6 chars) — they're likely real abbreviations
        if len(s.replace(" ", "")) <= 6:
            return s
        return s.title()

    # Find sequences of 2+ uppercase words (7+ chars total)
    text = _re2.sub(r'\b[A-ZА-ЯЁ][A-ZА-ЯЁ\s]{6,}?\b', _fix_caps, text)

    # Also handle standalone long uppercase words (7+ chars)
    def _fix_long_upper_word(match):
        w = match.group(0)
        if len(w) <= 6:
            return w
        return w.title()

    text = _re2.sub(r'\b[A-ZА-ЯЁ]{7,}\b', _fix_long_upper_word, text)

    return text


def _is_tautology(text: str) -> bool:
    """Detect tautological translations like 'The job is a job.' or 'The project is a project.'"""
    import re as _re2
    text = text.strip().rstrip(".")
    # Pattern: "The/A X is a/the X" or "X is X"
    m = _re2.match(r'^(?:the|a|an)?\s*(.+?)\s+(?:is|are)\s+(?:the|a|an)?\s*(.+)$', text, _re2.IGNORECASE)
    if m:
        a, b = m.group(1).strip().lower(), m.group(2).strip().lower()
        if a == b:
            return True
    return False


def nllb_translate(text: str, src_lang: str, tgt_lang: str) -> str:
    """Pure NLLB translation of a single segment."""
    preprocessed = _preprocess_for_nllb(text)
    nllb_tokenizer.src_lang = src_lang
    tokens = nllb_tokenizer.convert_ids_to_tokens(
        nllb_tokenizer.encode(preprocessed)
    )
    output = translator.translate_batch(
        [tokens], target_prefix=[[tgt_lang]]
    )
    raw = nllb_tokenizer.decode(
        nllb_tokenizer.convert_tokens_to_ids(output[0].hypotheses[0])
    )
    result = _clean_nllb_output(raw, tgt_lang)
    result = _dedup_repetitions(result)
    # If translation is a tautology, return the original text as-is
    if _is_tautology(result):
        return text
    return result


def nllb_translate_batch(texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
    """Translate multiple segments in one CTranslate2 batch call for efficiency."""
    if not texts:
        return []
    nllb_tokenizer.src_lang = src_lang
    preprocessed = [_preprocess_for_nllb(t) for t in texts]
    all_tokens = []
    for text in preprocessed:
        tokens = nllb_tokenizer.convert_ids_to_tokens(
            nllb_tokenizer.encode(text)
        )
        all_tokens.append(tokens)

    prefixes = [[tgt_lang]] * len(texts)
    outputs = translator.translate_batch(all_tokens, target_prefix=prefixes)

    results = []
    for i, out in enumerate(outputs):
        raw = nllb_tokenizer.decode(
            nllb_tokenizer.convert_tokens_to_ids(out.hypotheses[0])
        )
        cleaned = _clean_nllb_output(raw, tgt_lang)
        cleaned = _dedup_repetitions(cleaned)
        # If translation is a tautology, keep original text
        if _is_tautology(cleaned):
            results.append(texts[i])
        else:
            results.append(cleaned)
    return results


async def translate_text(text: str, src_lang: str, tgt_lang: str, refine: bool = False) -> str:
    """Full pipeline: NLLB → (optional) dictionary + RAG + LLM refinement."""
    translation = nllb_translate(text, src_lang, tgt_lang)

    if refine and RAG_ENABLED:
        terms = find_terms(text)
        context = retrieve(text)
        log.debug("Refinement: %d terms, %d context docs", len(terms), len(context))
        translation = await refine_with_llm(
            source=text, translation=translation,
            src_lang=src_lang, tgt_lang=tgt_lang,
            terms=terms, context=context,
        )

    return translation


# ================= BATCH WORKER =================

BATCH_SIZE = ncfg.get("batch_size", 8)
MAX_BATCH_WAIT = ncfg.get("max_batch_wait", 0.01)

_queue: asyncio.Queue = asyncio.Queue()
_results: dict[str, asyncio.Future] = {}


async def _batch_worker():
    """Collects requests into batches for efficient GPU utilization."""
    while True:
        first = await _queue.get()
        batch = [first]

        deadline = monotonic() + MAX_BATCH_WAIT
        while len(batch) < BATCH_SIZE and monotonic() < deadline:
            try:
                item = _queue.get_nowait()
                batch.append(item)
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.001)

        for item in batch:
            req_id = item["id"]
            try:
                result = await translate_text(
                    item["text"], item["src"], item["tgt"],
                    refine=item.get("refine", False),
                )
                _results[req_id].set_result(result)
            except Exception as e:
                log.error("Translation error for %s: %s", req_id, e)
                _results[req_id].set_exception(e)

# ================= FASTAPI =================

@asynccontextmanager
async def lifespan(application: FastAPI):
    task = asyncio.create_task(_batch_worker())
    log.info("Batch worker started (batch_size=%d)", BATCH_SIZE)
    yield
    task.cancel()
    log.info("Batch worker stopped")


app = FastAPI(title="NLLB Translation Service", lifespan=lifespan)


class TranslateRequest(BaseModel):
    text: str
    src_lang: str  # "rus_Cyrl", "eng_Latn", "kaz_Cyrl"
    tgt_lang: str


class TranslateResponse(BaseModel):
    translation: str
    request_id: str
    refined: bool


async def _enqueue(text: str, src: str, tgt: str, refine: bool) -> str:
    req_id = str(uuid.uuid4())
    future = asyncio.get_event_loop().create_future()
    _results[req_id] = future

    await _queue.put({
        "id": req_id, "text": text,
        "src": src, "tgt": tgt, "refine": refine,
    })

    try:
        translation = await asyncio.wait_for(future, timeout=1800.0)
    except asyncio.TimeoutError:
        _results.pop(req_id, None)
        raise HTTPException(status_code=504, detail="Translation timed out")
    finally:
        _results.pop(req_id, None)

    return req_id, translation


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "nllb_device": ncfg["device"],
        "rag_enabled": RAG_ENABLED,
        "rag_tiers": {
            "skip_max_chars": TIER_SKIP_MAX_CHARS,
            "ollama_max_terms": TIER_OLLAMA_MAX_TERMS,
        } if RAG_ENABLED else None,
        "dictionary_terms": len(dictionary),
        "faiss_vectors": faiss_index.ntotal,
    }


@app.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    """Fast NLLB-only translation."""
    req_id, translation = await _enqueue(req.text, req.src_lang, req.tgt_lang, refine=False)
    return TranslateResponse(translation=translation, request_id=req_id, refined=False)


@app.post("/translate/refined", response_model=TranslateResponse)
async def translate_refined(req: TranslateRequest):
    """NLLB translation + LLM refinement with dictionary and RAG context."""
    if not RAG_ENABLED:
        raise HTTPException(
            status_code=400,
            detail="RAG refinement is disabled. Set rag.enabled=true in config.yaml",
        )
    req_id, translation = await _enqueue(req.text, req.src_lang, req.tgt_lang, refine=True)
    return TranslateResponse(translation=translation, request_id=req_id, refined=True)


# ================= DOCUMENT TRANSLATION =================

import io
import re as _re

MAX_SEGMENT_CHARS = 500  # NLLB works best with segments up to ~200 tokens


def segment_text(text: str) -> list[str]:
    """Split text into translation-friendly segments by sentences/paragraphs.
    Preserves empty lines as separate segments to maintain document structure."""
    lines = text.split("\n")
    segments = []
    buffer = ""

    for line in lines:
        stripped = line.strip()

        # Empty line = paragraph break, flush buffer
        if not stripped:
            if buffer:
                segments.append(buffer)
                buffer = ""
            segments.append("")  # preserve blank line
            continue

        # Sentence splitting within a line
        sentences = _re.split(r'(?<=[.!?])\s+', stripped)
        for sent in sentences:
            if not sent.strip():
                continue
            if len(buffer) + len(sent) + 1 > MAX_SEGMENT_CHARS and buffer:
                segments.append(buffer)
                buffer = sent
            else:
                buffer = f"{buffer} {sent}".strip() if buffer else sent

    if buffer:
        segments.append(buffer)

    return segments


DOC_BATCH_SIZE = ncfg.get("batch_size", 8)


async def translate_document_text(
    text: str, src_lang: str, tgt_lang: str, refine: bool = False,
) -> str:
    """Translate a long text by segmenting, batch-translating, and reassembling."""
    segments = segment_text(text)

    # Separate non-empty segments for translation, track their indices
    to_translate = []  # (index_in_segments, text)
    for i, seg in enumerate(segments):
        if seg.strip():
            to_translate.append((i, seg))

    # Batch translate through NLLB
    translated_map = {}
    for batch_start in range(0, len(to_translate), DOC_BATCH_SIZE):
        batch = to_translate[batch_start : batch_start + DOC_BATCH_SIZE]
        batch_texts = [t for _, t in batch]
        batch_indices = [i for i, _ in batch]

        results = nllb_translate_batch(batch_texts, src_lang, tgt_lang)

        for idx, result in zip(batch_indices, results):
            translated_map[idx] = result

        log.debug(
            "Document batch %d-%d/%d translated",
            batch_start, batch_start + len(batch), len(to_translate),
        )

    # Optional LLM refinement (parallel per-segment)
    if refine and RAG_ENABLED:
        REFINE_CONCURRENCY = rcfg.get("max_concurrent_refine", 5)
        semaphore = asyncio.Semaphore(REFINE_CONCURRENCY)

        async def _refine_one(orig_idx: int, src_text: str):
            nllb_result = translated_map[orig_idx]
            terms = find_terms(src_text)
            context = retrieve(src_text)
            async with semaphore:
                result = await refine_with_llm(
                    source=src_text, translation=nllb_result,
                    src_lang=src_lang, tgt_lang=tgt_lang,
                    terms=terms, context=context,
                )
            translated_map[orig_idx] = result

        tasks = [_refine_one(idx, txt) for idx, txt in to_translate]
        await asyncio.gather(*tasks)
        log.info("Refined %d segments (concurrency=%d)", len(tasks), REFINE_CONCURRENCY)

    # Reassemble with structure preserved
    output = []
    for i, seg in enumerate(segments):
        if i in translated_map:
            output.append(translated_map[i])
        else:
            output.append("")  # blank line

    # Collapse excessive blank lines (more than 2 consecutive)
    final = _re.sub(r'\n{4,}', '\n\n\n', "\n".join(output))
    return final.strip()


def extract_text_from_upload(content: bytes, filename: str) -> str:
    """Extract plain text from uploaded file."""
    suffix = os.path.splitext(filename)[1].lower()

    if suffix == ".txt":
        # Try utf-8, fall back to cp1251 (common for Russian docs)
        for enc in ("utf-8", "cp1251", "latin-1"):
            try:
                return content.decode(enc)
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", errors="replace")

    elif suffix == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs)

    elif suffix == ".rtf":
        from striprtf.striprtf import rtf_to_text
        raw = content.decode("utf-8", errors="ignore")
        return rtf_to_text(raw)

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Use .txt, .docx, or .rtf",
        )


class DocumentResponse(BaseModel):
    translation: str
    request_id: str
    refined: bool
    segments_count: int


@app.post("/translate/document", response_model=DocumentResponse)
async def translate_document(
    file: UploadFile = File(...),
    src_lang: str = Form(...),
    tgt_lang: str = Form(...),
    refine: bool = Form(False),
):
    """Translate an uploaded document (.txt, .docx, .rtf).
    Segments the text, translates each segment, and returns the full translation."""
    if refine and not RAG_ENABLED:
        raise HTTPException(
            status_code=400,
            detail="RAG refinement is disabled. Set rag.enabled=true in config.yaml",
        )

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    text = extract_text_from_upload(content, file.filename)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text extracted from file")

    segments = segment_text(text)
    log.info(
        "Document %s: %d chars, %d segments, refine=%s",
        file.filename, len(text), len(segments), refine,
    )

    translation = await translate_document_text(text, src_lang, tgt_lang, refine=refine)

    return DocumentResponse(
        translation=translation,
        request_id=str(uuid.uuid4()),
        refined=refine,
        segments_count=len([s for s in segments if s.strip()]),
    )


@app.post("/translate/text", response_model=DocumentResponse)
async def translate_long_text(req: TranslateRequest, refine: bool = False):
    """Translate a long text (auto-segmented). Use for texts longer than a few sentences."""
    if refine and not RAG_ENABLED:
        raise HTTPException(
            status_code=400,
            detail="RAG refinement is disabled. Set rag.enabled=true in config.yaml",
        )

    segments = segment_text(req.text)
    translation = await translate_document_text(
        req.text, req.src_lang, req.tgt_lang, refine=refine,
    )

    return DocumentResponse(
        translation=translation,
        request_id=str(uuid.uuid4()),
        refined=refine,
        segments_count=len([s for s in segments if s.strip()]),
    )
