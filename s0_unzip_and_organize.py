"""
unzip_and_organize.py — Разархивация PBR-текстур из PolyHaven.

Скрипт проходит по исходной папке "source_polyhaven",
находит все zip-файлы и распаковывает их в dataset/raw/<класс>/<текстура>/.

Архивы НЕ удаляются и НЕ перемещаются — они остаются в исходной папке
как "золотой фонд".

Структура входа:
    source_polyhaven/
    ├── 1. Forest Floor/
    │   ├── brown_mud_leaves_01_2k.zip
    │   └── ...
    └── ...

Структура выхода:
    dataset/raw/
    ├── 1. Forest Floor/
    │   ├── brown_mud_leaves_01_2k/
    │   │   ├── brown_mud_leaves_01_diff_2k.png
    │   │   ├── brown_mud_leaves_01_nor_gl_2k.png
    │   │   └── brown_mud_leaves_01_arm_2k.png
    │   └── ...
    └── ...

Литература:
    Python docs — zipfile, shutil, pathlib.
    McConnell, S. (2004). Code Complete (2nd ed.) — структура скрипта.
"""

import shutil
import zipfile
from pathlib import Path


# ============================================================
# 1. КОНСТАНТЫ
# ============================================================

PROJECT_ROOT = Path(__file__).parent
SOURCE_DIR = PROJECT_ROOT / "source_polyhaven"
TARGET_DIR = PROJECT_ROOT / "dataset" / "raw"

# Файлы-мусор, которые могут попасть в архив (особенно из macOS)
IGNORED_NAMES = {"__MACOSX", ".DS_Store", "Thumbs.db", ".git"}


# ============================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def is_junk(name: str) -> bool:
    """
    Проверяет, является ли имя файла/папки системным мусором.

    macOS при архивации добавляет папку __MACOSX и файлы .DS_Store.
    Windows — Thumbs.db. Их нужно игнорировать, иначе они попадут
    в датасет и сломают статистику.
    """
    parts = Path(name).parts
    return any(p in IGNORED_NAMES for p in parts)


def extract_zip(zip_path: Path, output_dir: Path) -> int:
    """
    Разархивирует zip в output_dir, пропуская системный мусор.
    Возвращает число извлечённых файлов.

    Используем zipfile (стандартная библиотека Python) — не требует
    установки сторонних пакетов.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.namelist():
            if member.endswith("/"):
                continue   # папка, не файл
            if is_junk(member):
                continue   # системный мусор

            # Извлекаем с сохранением только имени файла
            # (без вложенных папок внутри архива, если они есть)
            filename = Path(member).name
            target_file = output_dir / filename

            with archive.open(member) as src, open(target_file, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    return extracted


def flatten_single_subfolder(folder: Path) -> None:
    """
    Если внутри папки оказалась одна-единственная вложенная папка,
    "поднимаем" её содержимое на уровень выше.

    Зачем: некоторые архивы PolyHaven (и особенно вложенные) могут
    содержать структуру типа:
        <output_dir>/brown_mud_leaves_01_2k/*.png
    вместо
        <output_dir>/*.png

    Мы хотим единый вид: PNG всегда в корне папки текстуры.
    """
    items = [p for p in folder.iterdir() if not is_junk(str(p))]

    if len(items) == 1 and items[0].is_dir():
        inner = items[0]
        for child in inner.iterdir():
            if is_junk(str(child)):
                continue
            child.rename(folder / child.name)
        inner.rmdir()   # удаляем опустевшую папку


# ============================================================
# 3. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def process_all() -> None:
    """
    Проходит по всем классам и всем zip-файлам внутри них.
    Для каждого архива создаёт папку в dataset/raw/ и распаковывает.
    """
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена исходная папка: {SOURCE_DIR}\n"
            f"Проверь путь SOURCE_DIR в начале скрипта."
        )

    total_zips = 0
    total_files = 0

    # Итерируемся по классам (папки верхнего уровня)
    for class_dir in sorted(SOURCE_DIR.iterdir()):
        if not class_dir.is_dir() or is_junk(str(class_dir)):
            continue

        class_name = class_dir.name
        print(f"\n=== Класс: {class_name} ===")

        # Итерируемся по zip-файлам внутри класса
        zip_files = sorted(class_dir.glob("*.zip"))
        if not zip_files:
            print("  zip-файлы не найдены")
            continue

        for zip_path in zip_files:
            # Имя папки = имя архива без расширения .zip
            texture_name = zip_path.stem      # "brown_mud_leaves_01_2k"
            output_dir = TARGET_DIR / class_name / texture_name

            # Пропускаем, если уже разархивировано
            if output_dir.exists() and any(output_dir.glob("*.png")):
                print(f"  [skip] {texture_name} — уже есть")
                continue

            # Разархивируем
            try:
                n = extract_zip(zip_path, output_dir)
                flatten_single_subfolder(output_dir)
                print(f"  [ok]   {texture_name} — {n} файлов")
                total_zips += 1
                total_files += n
            except zipfile.BadZipFile:
                print(f"  [err]  {texture_name} — архив повреждён")
            except Exception as e:
                print(f"  [err]  {texture_name} — {e}")

    print(f"\n=== Итого ===")
    print(f"Обработано архивов: {total_zips}")
    print(f"Извлечено файлов:   {total_files}")
    print(f"Результат: {TARGET_DIR}")


# ============================================================
# 4. ТОЧКА ВХОДА
# ============================================================

if __name__ == "__main__":
    process_all()