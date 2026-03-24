"""
Test document translation endpoints.
Translates files from selected/ folders via /translate/document and /translate/text.
Saves translations to translated/ folder.

Usage:
  python test_documents.py
  python test_documents.py --refine          # with LLM refinement
  python test_documents.py --file path.docx  # translate a specific file
"""
import argparse
import httpx
import os
import sys
import time
import traceback
from datetime import datetime
from io import StringIO
from pathlib import Path

BASE_URL = "http://localhost:9000"
SELECTED_DIR = Path("selected")
OUTPUT_DIR = Path("translated")
LOG_FILE = f"test_doc_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

_log_buf = StringIO()


def log(msg: str = ""):
    print(msg)
    _log_buf.write(msg + "\n")


def save_log():
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(_log_buf.getvalue())
    print(f"\nFull log saved to: {LOG_FILE}")


LANG_MAP = {
    "eng": "eng_Latn",
    "rus": "rus_Cyrl",
    "kaz": "kaz_Cyrl",
}

# Which target languages to translate each source into
TRANSLATE_TARGETS = {
    "eng": ["rus_Cyrl", "kaz_Cyrl"],
    "rus": ["eng_Latn", "kaz_Cyrl"],
    "kaz": ["rus_Cyrl", "eng_Latn"],
}

SUPPORTED_EXT = {".txt", ".docx", ".rtf"}


def check_health() -> bool:
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=10)
        r.raise_for_status()
        data = r.json()
        log("Service health:")
        for k, v in data.items():
            log(f"  {k}: {v}")
        log()
        return True
    except Exception as e:
        log(f"Service not available: {e}")
        return False


def translate_file(
    filepath: Path, src_lang: str, tgt_lang: str, refine: bool,
) -> tuple[bool, str, float]:
    """Upload file to /translate/document. Returns (success, translation, elapsed)."""
    start = time.perf_counter()
    try:
        with open(filepath, "rb") as f:
            r = httpx.post(
                f"{BASE_URL}/translate/document",
                files={"file": (filepath.name, f)},
                data={
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                    "refine": "true" if refine else "false",
                },
                timeout=1800,
            )
        elapsed = time.perf_counter() - start

        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text}", elapsed

        data = r.json()
        return True, data["translation"], elapsed

    except Exception as e:
        elapsed = time.perf_counter() - start
        return False, f"ERROR: {e}\n{traceback.format_exc()}", elapsed


def translate_text_long(
    text: str, src_lang: str, tgt_lang: str, refine: bool,
) -> tuple[bool, str, float]:
    """Send text to /translate/text. Returns (success, translation, elapsed)."""
    start = time.perf_counter()
    try:
        r = httpx.post(
            f"{BASE_URL}/translate/text",
            params={"refine": str(refine).lower()},
            json={
                "text": text,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
            },
            timeout=1800,
        )
        elapsed = time.perf_counter() - start

        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text}", elapsed

        data = r.json()
        return True, data["translation"], elapsed

    except Exception as e:
        elapsed = time.perf_counter() - start
        return False, f"ERROR: {e}\n{traceback.format_exc()}", elapsed


def save_translation(
    filepath: Path, src_lang_dir: str, tgt_lang: str,
    translation: str, refine: bool,
):
    """Save translation to translated/<tgt>/<original_name>_<tgt>.txt"""
    tgt_short = {v: k for k, v in LANG_MAP.items()}.get(tgt_lang, tgt_lang)
    suffix = "_refined" if refine else ""
    out_dir = OUTPUT_DIR / tgt_short
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = filepath.stem
    out_path = out_dir / f"{stem}_{tgt_short}{suffix}.txt"
    out_path.write_text(translation, encoding="utf-8")
    return out_path


def process_file(filepath: Path, src_lang_dir: str, refine: bool) -> bool:
    """Translate one file to all target languages."""
    src_lang = LANG_MAP[src_lang_dir]
    targets = TRANSLATE_TARGETS.get(src_lang_dir, [])
    all_ok = True

    for tgt_lang in targets:
        tgt_short = {v: k for k, v in LANG_MAP.items()}.get(tgt_lang, tgt_lang)
        log(f"  → {tgt_short}: ", )

        ok, result, elapsed = translate_file(filepath, src_lang, tgt_lang, refine)

        if ok:
            out_path = save_translation(
                filepath, src_lang_dir, tgt_lang, result, refine,
            )
            preview = result[:150].replace("\n", " ")
            log(f"    OK ({elapsed:.1f}s, {len(result)} chars)")
            log(f"    Saved: {out_path}")
            log(f"    Preview: {preview}...")
        else:
            log(f"    FAIL ({elapsed:.1f}s)")
            log(f"    {result[:300]}")
            all_ok = False

        log()

    return all_ok


def run_selected_tests(refine: bool, max_per_lang: int = 3):
    """Translate sample files from selected/ folders."""
    passed = 0
    failed = 0
    total_start = time.perf_counter()

    for lang_dir in sorted(SELECTED_DIR.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        if lang not in LANG_MAP:
            continue

        log(f"{'=' * 60}")
        log(f"Source: {lang}/ → targets: {TRANSLATE_TARGETS.get(lang, [])}")
        log(f"{'=' * 60}")

        files = sorted(
            [f for f in lang_dir.iterdir() if f.suffix.lower() in SUPPORTED_EXT]
        )[:max_per_lang]

        if not files:
            log(f"  No supported files found\n")
            continue

        for fpath in files:
            log(f"\n--- {fpath.name} ({fpath.stat().st_size / 1024:.1f} KB) ---")
            if process_file(fpath, lang, refine):
                passed += 1
            else:
                failed += 1

    total_time = time.perf_counter() - total_start
    log(f"\n{'=' * 60}")
    log(f"RESULTS: {passed} passed, {failed} failed, {total_time:.1f}s total")
    log(f"Translations saved to: {OUTPUT_DIR}/")
    log(f"{'=' * 60}")
    return failed == 0


def run_single_file(filepath: str, refine: bool):
    """Translate a single specified file."""
    fpath = Path(filepath)
    if not fpath.exists():
        log(f"File not found: {fpath}")
        return False

    # Guess source language from parent dir name or ask
    lang_dir = fpath.parent.name
    if lang_dir not in LANG_MAP:
        log(f"Cannot detect source language from path. Parent dir should be eng/rus/kaz.")
        log(f"Got: {lang_dir}")
        return False

    log(f"--- {fpath.name} ({fpath.stat().st_size / 1024:.1f} KB) ---")
    return process_file(fpath, lang_dir, refine)


def main():
    parser = argparse.ArgumentParser(description="Test document translation")
    parser.add_argument("--refine", action="store_true", help="Use LLM refinement")
    parser.add_argument("--file", type=str, help="Translate a specific file")
    parser.add_argument("--max", type=int, default=3, help="Max files per language")
    args = parser.parse_args()

    log(f"Test run: {datetime.now().isoformat()}")
    log(f"Target: {BASE_URL}")
    log(f"Refine: {args.refine}")
    log()

    if not check_health():
        log("Start the service first: uvicorn app:app --host 0.0.0.0 --port 9000")
        save_log()
        sys.exit(1)

    if args.file:
        ok = run_single_file(args.file, args.refine)
    else:
        ok = run_selected_tests(args.refine, max_per_lang=args.max)

    save_log()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
