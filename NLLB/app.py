"""
NLLB Translation Service with optional LLM-based RAG refinement.

Pipeline:
  1. Aho-Corasick finds dictionary terms in source text
  2. Terms replaced with placeholders before NLLB translation
  3. NLLB translates clean text
  4. Placeholders replaced with target-language terms
  5. (Optional) LLM refines translation using RAG context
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
from fastapi import FastAPI, HTTPException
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


# ================= DICTIONARY + AHO-CORASICK =================

MIN_TERM_LENGTH = 2

dcfg = CFG["dictionary"]
with open(dcfg["dict_path"], "r", encoding="utf-8") as f:
    raw_dictionary = json.load(f)

# Split dictionary: abbreviations (ALL CAPS source) vs regular terms
abbrev_dict = {}
regular_dict = {}
for k, v in raw_dictionary.items():
    if len(k) < MIN_TERM_LENGTH:
        continue
    # Detect abbreviations: all-ASCII, all-alpha, and originally uppercase
    # Keys in dict are lowercased, so check if uppercasing matches the key pattern
    if k.isascii() and k.isalpha() and k == k.lower() and len(k) <= 10:
        # Likely an abbreviation stored in lowercase — check if it looks like one
        # (short, all-alpha, ASCII, and the value is a multi-word expansion)
        words_in_value = len(v.split())
        if words_in_value >= 2 or len(k) <= 5:
            abbrev_dict[k] = (k.upper(), v)
            continue
    regular_dict[k] = v

log.info(
    "Dictionary loaded: %d abbreviations, %d regular terms",
    len(abbrev_dict), len(regular_dict),
)

# Aho-Corasick only for abbreviations (safe for placeholder replacement)
automaton = ahocorasick.Automaton()
for k_lower, (k_orig, v) in abbrev_dict.items():
    automaton.add_word(k_lower, (k_lower, k_orig, v))
if abbrev_dict:
    automaton.make_automaton()

# Full dictionary for LLM context hints
full_dictionary = {k: v for k, v in raw_dictionary.items() if len(k) >= MIN_TERM_LENGTH}


def _is_word_boundary(text: str, start: int, end: int) -> bool:
    """Check that match is at word boundaries (not inside another word)."""
    if start > 0 and text[start - 1].isalnum():
        return False
    if end < len(text) - 1 and text[end + 1].isalnum():
        return False
    return True


def find_abbreviations(text: str) -> list[tuple[str, str, str]]:
    """Find abbreviation matches. Returns list of (lowercase_key, original_abbrev, expansion)."""
    if not abbrev_dict:
        return []
    text_lower = text.lower()
    matches = []
    for end_idx, (k_lower, k_orig, expansion) in automaton.iter(text_lower):
        start_idx = end_idx - len(k_lower) + 1
        if _is_word_boundary(text_lower, start_idx, end_idx):
            matches.append((start_idx, end_idx, k_lower, k_orig, expansion))
    # remove overlapping: keep longest
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    filtered = []
    last_end = -1
    for start, end, k_lower, k_orig, expansion in matches:
        if start > last_end:
            filtered.append((k_lower, k_orig, expansion))
            last_end = end
    return filtered


def find_context_terms(text: str) -> list[tuple[str, str]]:
    """Find all dictionary terms in text for LLM context (not for placeholder replacement)."""
    text_lower = text.lower()
    found = []
    for k, v in full_dictionary.items():
        if k.lower() in text_lower:
            found.append((k, v))
    return found


# ================= PLACEHOLDER LOGIC =================
# Abbreviations: keep them as-is in text (NLLB handles them),
# but if we know the expansion, we can help via post-processing.
# Only replace abbreviations with placeholders when we're confident
# about the direction.

PLACEHOLDER_TPL = "<t{}>"
PLACEHOLDER_RE = re.compile(r"<\s*t\s*(\d+)\s*>", re.IGNORECASE)


def replace_abbrevs_with_placeholders(
    text: str, abbrevs: list[tuple[str, str, str]]
) -> tuple[str, dict[int, str]]:
    """Replace abbreviations with placeholders. Returns modified text and index->original_abbrev map.
    We keep the original abbreviation to restore after translation (abbreviations are universal)."""
    mapping = {}
    result = text
    for i, (k_lower, k_orig, _expansion) in enumerate(abbrevs):
        ph = PLACEHOLDER_TPL.format(i)
        mapping[i] = k_orig  # restore the abbreviation itself, not the expansion
        result = re.sub(
            r'\b' + re.escape(k_lower) + r'\b', ph, result, flags=re.IGNORECASE
        )
    return result, mapping


def restore_placeholders(text: str, mapping: dict[int, str]) -> str:
    """Replace placeholders (including mangled variants) back with values."""
    def _replacer(m):
        idx = int(m.group(1))
        return mapping.get(idx, m.group(0))
    return PLACEHOLDER_RE.sub(_replacer, text)


# ================= LLM REFINEMENT (OPTIONAL) =================

rcfg = CFG.get("rag", {})
RAG_ENABLED = rcfg.get("enabled", False)
RAG_PROVIDER = rcfg.get("provider", "ollama")

REFINE_PROMPT_TPL = """You are a professional translator post-editor.
Given a machine translation and reference context, improve the translation quality.
Fix terminology, grammar, and style. Keep the meaning. Output ONLY the improved translation.

Source ({src_lang}): {source}

Machine translation ({tgt_lang}): {translation}

Reference context:
{context}

Terminology:
{terms}

Improved translation ({tgt_lang}):"""


async def refine_with_llm(
    source: str, translation: str,
    src_lang: str, tgt_lang: str,
    terms: list[tuple[str, str]], context: list[str],
) -> str:
    if not RAG_ENABLED:
        return translation

    terms_block = "\n".join(f"  {s} → {t}" for s, t in terms) or "(none)"
    ctx_block = "\n".join(f"  - {c[:200]}" for c in context) or "(none)"

    prompt = REFINE_PROMPT_TPL.format(
        src_lang=src_lang, tgt_lang=tgt_lang,
        source=source, translation=translation,
        context=ctx_block, terms=terms_block,
    )

    try:
        if RAG_PROVIDER == "ollama":
            return await _call_ollama(prompt)
        elif RAG_PROVIDER == "openai":
            return await _call_openai(prompt)
        else:
            log.warning("Unknown RAG provider: %s", RAG_PROVIDER)
            return translation
    except Exception as e:
        log.error("LLM refinement failed: %s", e)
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
    """Remove language prefix, <unk>, and other NLLB artifacts from output."""
    # Remove target language tag if present at start
    text = text.strip()
    if text.startswith(tgt_lang):
        text = text[len(tgt_lang):].strip()
    # Remove common artifacts
    text = text.replace("<unk>", "").replace("</s>", "").replace("<s>", "")
    text = text.strip()
    return text


async def translate_text(text: str, src_lang: str, tgt_lang: str) -> str:
    # 1. Find abbreviations (ALL-CAPS terms safe for placeholder replacement)
    abbrevs = find_abbreviations(text)
    log.debug("Found %d abbreviations in input", len(abbrevs))

    # 2. Replace abbreviations with placeholders to preserve them through translation
    clean_text, ph_map = replace_abbrevs_with_placeholders(text, abbrevs)
    log.debug("After placeholder replacement: %s", clean_text[:100])

    # 3. NLLB translate (clean text only)
    nllb_tokenizer.src_lang = src_lang
    tokens = nllb_tokenizer.convert_ids_to_tokens(
        nllb_tokenizer.encode(clean_text)
    )
    output = translator.translate_batch(
        [tokens], target_prefix=[[tgt_lang]]
    )
    raw_translation = nllb_tokenizer.decode(
        nllb_tokenizer.convert_tokens_to_ids(output[0].hypotheses[0])
    )

    # 4. Clean NLLB output
    translation = _clean_nllb_output(raw_translation, tgt_lang)

    # 5. Restore abbreviation placeholders
    translation = restore_placeholders(translation, ph_map)

    # 6. Optional LLM refinement with RAG context + full dictionary hints
    if RAG_ENABLED:
        context = retrieve(text)
        context_terms = find_context_terms(text)
        translation = await refine_with_llm(
            source=text, translation=translation,
            src_lang=src_lang, tgt_lang=tgt_lang,
            terms=context_terms, context=context,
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
        # wait for at least one item
        first = await _queue.get()
        batch = [first]

        # collect more items within the wait window
        deadline = monotonic() + MAX_BATCH_WAIT
        while len(batch) < BATCH_SIZE and monotonic() < deadline:
            try:
                item = _queue.get_nowait()
                batch.append(item)
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.001)

        # process batch
        for item in batch:
            req_id = item["id"]
            try:
                result = await translate_text(
                    item["text"], item["src"], item["tgt"]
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
    src_lang: str  # e.g. "rus_Cyrl", "eng_Latn", "kaz_Cyrl"
    tgt_lang: str


class TranslateResponse(BaseModel):
    translation: str
    request_id: str


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "nllb_device": ncfg["device"],
        "rag_enabled": RAG_ENABLED,
        "rag_provider": RAG_PROVIDER if RAG_ENABLED else None,
        "dictionary_abbreviations": len(abbrev_dict),
        "dictionary_regular_terms": len(regular_dict),
        "faiss_vectors": faiss_index.ntotal,
    }


@app.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    req_id = str(uuid.uuid4())
    future = asyncio.get_event_loop().create_future()
    _results[req_id] = future

    await _queue.put({
        "id": req_id,
        "text": req.text,
        "src": req.src_lang,
        "tgt": req.tgt_lang,
    })

    try:
        translation = await asyncio.wait_for(future, timeout=60.0)
    except asyncio.TimeoutError:
        _results.pop(req_id, None)
        raise HTTPException(status_code=504, detail="Translation timed out")
    finally:
        _results.pop(req_id, None)

    return TranslateResponse(translation=translation, request_id=req_id)
