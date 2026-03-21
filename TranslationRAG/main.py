"""
Точка входа: перевод документа через RAG-систему.

Использование:
    python main.py <имя_файла> <направление>

Примеры:
    python main.py contract.docx rus-eng
    python main.py report.docx eng-kaz
    python main.py agreement.txt kaz-rus

Направления: rus-eng, eng-rus, rus-kaz, kaz-rus, eng-kaz, kaz-eng
"""
import sys
import os

from config import BASE_DIR, SUPPORTED_DIRECTIONS
from indexer import get_or_create_vectorstore, _read_file
from translator import translate_text


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    filepath = sys.argv[1]
    direction = sys.argv[2].lower()

    if direction not in SUPPORTED_DIRECTIONS:
        print(f"[ERROR] Неподдерживаемое направление: {direction}")
        print(f"Доступные: {', '.join(sorted(SUPPORTED_DIRECTIONS))}")
        sys.exit(1)

    if not os.path.isfile(filepath):
        print(f"[ERROR] Файл не найден: {filepath}")
        sys.exit(1)

    source_lang, target_lang = direction.split("-")

    print(f"[INFO] Файл: {filepath}")
    print(f"[INFO] Направление: {source_lang} → {target_lang}")

    # Читаем исходный текст
    source_text = _read_file(os.path.abspath(filepath))
    if not source_text.strip():
        print("[ERROR] Файл пуст или не удалось прочитать.")
        sys.exit(1)

    print(f"[INFO] Прочитано {len(source_text)} символов")

    # Индексация / загрузка векторной базы
    print("[INFO] Подготовка векторной базы...")
    vectorstore = get_or_create_vectorstore()

    # Перевод
    print("[INFO] Перевод...")
    result = translate_text(source_text, source_lang, target_lang, vectorstore)

    # Сохраняем результат рядом с исходным файлом
    base, ext = os.path.splitext(filepath)
    out_path = f"{base}_{direction}.txt"

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(result)

    print(f"[OK] Перевод сохранен: {out_path}")
    print("---")
    print(result[:500] + ("..." if len(result) > 500 else ""))


if __name__ == "__main__":
    main()
