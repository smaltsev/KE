"""
Extract text from .docx / .doc / .rtf files in selected/ folders
and write docs.txt for FAISS indexing.
"""
import argparse
import yaml
from pathlib import Path


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_docx(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def extract_rtf(path: Path) -> str:
    from striprtf.striprtf import rtf_to_text
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return rtf_to_text(raw)


def extract_doc(path: Path) -> str:
    """Extract text from .doc via antiword (must be installed)."""
    import subprocess
    try:
        result = subprocess.run(
            ["antiword", str(path)],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            return result.stdout
    except FileNotFoundError:
        pass
    return ""


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix == ".docx":
            return extract_docx(path)
        elif suffix == ".rtf":
            return extract_rtf(path)
        elif suffix == ".doc":
            return extract_doc(path)
    except Exception as e:
        print(f"  WARN: failed to extract {path.name}: {e}")
    return ""


def chunk_text(text: str, max_chars: int = 500) -> list[str]:
    """Split text into chunks by paragraphs, respecting max_chars."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 1 > max_chars and current:
            chunks.append(current)
            current = p
        else:
            current = f"{current}\n{p}".strip() if current else p
    if current:
        chunks.append(current)
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Extract docs for FAISS")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--selected-dir", default="selected",
        help="Directory with eng/rus/kaz subfolders"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    docs_path = cfg["embeddings"]["docs_path"]
    selected = Path(args.selected_dir)

    all_chunks = []
    for lang_dir in sorted(selected.iterdir()):
        if not lang_dir.is_dir():
            continue
        print(f"Processing {lang_dir.name}/...")
        for fpath in sorted(lang_dir.iterdir()):
            if fpath.suffix.lower() not in (".docx", ".doc", ".rtf"):
                continue
            text = extract_text(fpath)
            if text:
                chunks = chunk_text(text)
                all_chunks.extend(chunks)
                print(f"  {fpath.name}: {len(chunks)} chunks")

    # deduplicate preserving order
    seen = set()
    unique = []
    for c in all_chunks:
        key = c.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)

    with open(docs_path, "w", encoding="utf-8") as f:
        for chunk in unique:
            # one chunk per line, replace newlines with spaces
            f.write(chunk.replace("\n", " ") + "\n")

    print(f"Saved {len(unique)} chunks to {docs_path}")


if __name__ == "__main__":
    main()
