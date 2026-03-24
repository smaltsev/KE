"""
Test script for NLLB Translation Service.
Run while the service is up: python test_service.py
"""
import httpx
import time
import sys
import traceback
from datetime import datetime
from io import StringIO

BASE_URL = "http://localhost:9000"
LOG_FILE = f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

_log_buf = StringIO()


def log(msg: str = ""):
    """Print to console and write to log buffer."""
    print(msg)
    _log_buf.write(msg + "\n")

# ================= TEST CASES =================

TESTS = [
    # rus -> eng
    {
        "name": "RUS→ENG: простое предложение",
        "text": "Договор купли-продажи нефтепродуктов",
        "src_lang": "rus_Cyrl",
        "tgt_lang": "eng_Latn",
    },
    {
        "name": "RUS→ENG: длинный текст",
        "text": (
            "Настоящий договор заключён между сторонами в целях "
            "обеспечения поставки оборудования для нефтегазовой отрасли. "
            "Все споры решаются в арбитражном суде города Астана."
        ),
        "src_lang": "rus_Cyrl",
        "tgt_lang": "eng_Latn",
    },
    # eng -> rus
    {
        "name": "ENG→RUS: simple sentence",
        "text": "The annual environmental report was submitted to the committee.",
        "src_lang": "eng_Latn",
        "tgt_lang": "rus_Cyrl",
    },
    # rus -> kaz
    {
        "name": "RUS→KAZ: простое предложение",
        "text": "Республика Казахстан является унитарным государством с президентской формой правления.",
        "src_lang": "rus_Cyrl",
        "tgt_lang": "kaz_Cyrl",
    },
    # kaz -> rus
    {
        "name": "KAZ→RUS: қарапайым сөйлем",
        "text": "Қазақстан Республикасы тәуелсіз мемлекет болып табылады.",
        "src_lang": "kaz_Cyrl",
        "tgt_lang": "rus_Cyrl",
    },
    # eng -> kaz
    {
        "name": "ENG→KAZ: simple sentence",
        "text": "The project aims to improve water supply in rural areas.",
        "src_lang": "eng_Latn",
        "tgt_lang": "kaz_Cyrl",
    },
    # термины из словаря
    {
        "name": "RUS→ENG: с терминами (ABS, ALARP)",
        "text": "Система ABS должна соответствовать принципу ALARP при проектировании.",
        "src_lang": "rus_Cyrl",
        "tgt_lang": "eng_Latn",
    },
]


def test_health():
    log("=" * 60)
    log("HEALTH CHECK")
    log("=" * 60)
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=10)
        r.raise_for_status()
        data = r.json()
        for k, v in data.items():
            log(f"  {k}: {v}")
        log()
        return True
    except Exception as e:
        log(f"  FAIL: {e}")
        log(f"  TRACEBACK:\n{traceback.format_exc()}")
        log()
        return False


def test_translate(test: dict, endpoint: str = "/translate") -> bool:
    name = test["name"]
    payload = {k: v for k, v in test.items() if k != "name"}
    log(f"--- {name} [{endpoint}] ---")
    log(f"  SRC_LANG: {payload['src_lang']} → TGT_LANG: {payload['tgt_lang']}")
    log(f"  IN:  {payload['text']}")

    start = time.perf_counter()
    try:
        r = httpx.post(f"{BASE_URL}{endpoint}", json=payload, timeout=120)
        elapsed = time.perf_counter() - start
        log(f"  HTTP: {r.status_code}")

        if r.status_code != 200:
            log(f"  RESPONSE BODY: {r.text}")
            log(f"  TIME: {elapsed:.2f}s")
            log(f"  STATUS: FAIL")
            log()
            return False

        data = r.json()
        log(f"  OUT: {data['translation']}")
        log(f"  REFINED: {data.get('refined', 'N/A')}")
        log(f"  ID:  {data['request_id']}")
        log(f"  TIME: {elapsed:.2f}s")
        log(f"  STATUS: OK")
        log()
        return True
    except Exception as e:
        elapsed = time.perf_counter() - start
        log(f"  FAIL: {e} ({elapsed:.2f}s)")
        log(f"  TRACEBACK:\n{traceback.format_exc()}")
        log()
        return False


def main():
    log(f"Test run: {datetime.now().isoformat()}")
    log(f"Target: {BASE_URL}")
    log()

    if not test_health():
        log("Service is not running. Start it first:")
        log("  uvicorn app:app --host 0.0.0.0 --port 9000")
        _save_log()
        sys.exit(1)

    log("=" * 60)
    log("TRANSLATION TESTS — /translate (NLLB only)")
    log("=" * 60)

    passed = 0
    failed = 0
    total_start = time.perf_counter()

    for t in TESTS:
        if test_translate(t, "/translate"):
            passed += 1
        else:
            failed += 1

    # Test /translate/refined — may return 400 if RAG disabled, that's expected
    log("=" * 60)
    log("TRANSLATION TESTS — /translate/refined (NLLB + LLM)")
    log("=" * 60)

    refined_passed = 0
    refined_failed = 0
    refined_skipped = False

    for t in TESTS:
        result = test_translate(t, "/translate/refined")
        if result:
            refined_passed += 1
        else:
            refined_failed += 1
            # Check if it's because RAG is disabled (expected)
            try:
                r = httpx.post(
                    f"{BASE_URL}/translate/refined",
                    json={k: v for k, v in t.items() if k != "name"},
                    timeout=10,
                )
                if r.status_code == 400 and "disabled" in r.text.lower():
                    refined_skipped = True
                    log("  (RAG disabled — /translate/refined tests skipped)")
                    log()
                    break
            except Exception:
                pass

    total_time = time.perf_counter() - total_start
    log("=" * 60)
    log(f"/translate:         {passed} passed, {failed} failed")
    if refined_skipped:
        log(f"/translate/refined: skipped (RAG disabled)")
    else:
        log(f"/translate/refined: {refined_passed} passed, {refined_failed} failed")
    log(f"Total time: {total_time:.2f}s")
    log("=" * 60)

    _save_log()
    sys.exit(1 if failed else 0)


def _save_log():
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(_log_buf.getvalue())
    print(f"\nFull log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()
