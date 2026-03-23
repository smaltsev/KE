"""
Prepare dict.json from translation_dictionary.json.
Cleans noisy entries, normalizes, deduplicates.
"""
import json
import argparse
import yaml
from pathlib import Path


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_entry(src: str, tgt: str, max_len: int) -> tuple[str, str] | None:
    if not src or not tgt:
        return None
    src, tgt = src.strip(), tgt.strip()
    if len(src) > max_len or len(tgt) > max_len:
        return None
    if src.lower() == tgt.lower():
        return None
    return src.lower(), tgt


def main():
    parser = argparse.ArgumentParser(description="Prepare dictionary")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["dictionary"]

    with open(dcfg["source_path"], "r", encoding="utf-8") as f:
        raw = json.load(f)

    max_len = dcfg.get("max_term_length", 100)
    clean = {}

    for entry in raw:
        src = entry.get("source", "")
        tgt = entry.get("translation", "")
        pair = clean_entry(src, tgt, max_len)
        if pair:
            clean[pair[0]] = pair[1]

    out_path = dcfg["dict_path"]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(clean)} entries to {out_path}")


if __name__ == "__main__":
    main()
