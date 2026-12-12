"""
generate_dataset.py — Пакетная модификация PBR-текстур (по классам).

При запуске:
    1. Показывает список классов в dataset/raw/.
    2. Просит выбрать один класс (или 0 — все).
    3. Обрабатывает только выбранный класс.
    4. ДОПОЛНЯЕТ dataset/metadata.csv (не перезаписывает).
    5. Пишет dataset/errors.log.

Пропуск существующих: ВКЛ (SKIP_EXISTING=True) — повторный запуск
не перезапишет уже сгенерированные комбинации. Это позволяет
работать по классам и прерывать/возобновлять безопасно.

Зависимости:
    tqdm.
"""

import csv
import time
from pathlib import Path

from tqdm import tqdm

from s1_modify_texture import (
    modify_texture,
    RAW_DIR,
    GEN_DIR,
    HUMIDITY_LEVELS,
    WEATHERING_LEVELS,
)


# ============================================================
# 1. КОНСТАНТЫ
# ============================================================

PROJECT_ROOT = Path(__file__).parent
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
ERROR_LOG_PATH = PROJECT_ROOT / "dataset" / "errors.log"

COMBOS_PER_TEXTURE = len(WEATHERING_LEVELS) * len(HUMIDITY_LEVELS)
CONSOLE_ERROR_TAIL = 20

SKIP_EXISTING = True                 # пропускать уже готовые комбинации
PAUSE_BETWEEN_TEXTURES = 0.0         # пауза между текстурами, сек


# ============================================================
# 2. ВЫБОР КЛАССА
# ============================================================

def ask_class() -> list[Path]:
    """Показывает список классов, просит выбрать один (или все)."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка: {RAW_DIR}\n"
            f"Сначала запусти unzip_and_organize.py."
        )

    classes = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
    if not classes:
        print(f"В {RAW_DIR} нет папок-классов.")
        raise SystemExit(1)

    print()
    print("=" * 60)
    print("Доступные классы:")
    print("=" * 60)
    for i, cls in enumerate(classes, start=1):
        n = len([d for d in cls.iterdir() if d.is_dir()])
        print(f"  [{i}] {cls.name}   ({n} текстур)")
    print(f"  [0] ВСЕ классы")
    print("=" * 60)
    print()

    while True:
        raw = input("Какой класс обрабатывать? Введи номер: ").strip()
        if raw == "":
            print("  Пустой ввод.")
            continue
        try:
            num = int(raw)
        except ValueError:
            print(f"  Не число: '{raw}'.")
            continue

        if num == 0:
            print(f"  Выбрано: ВСЕ ({len(classes)} шт.)")
            return classes
        if 1 <= num <= len(classes):
            chosen = classes[num - 1]
            print(f"  Выбрано: {chosen.name}")
            return [chosen]
        print(f"  Номер {num} вне диапазона 0..{len(classes)}.")


# ============================================================
# 3. ПОИСК ФАЙЛОВ ТЕКСТУРЫ
# ============================================================

def find_texture_files(texture_dir: Path) -> dict | None:
    """Ищет 3 исходных PNG, пропуская сгенерированные."""
    diff_file = None
    nor_file = None
    arm_file = None

    for f in texture_dir.glob("*.png"):
        name_lower = f.name.lower()
        if "_w0_" in name_lower or "_w1_" in name_lower or "_w2_" in name_lower:
            continue
        if "_diff" in name_lower or "_albedo" in name_lower:
            diff_file = f
        elif "_nor_gl" in name_lower or "_normal" in name_lower:
            nor_file = f
        elif "_arm" in name_lower or "_ao_rough" in name_lower:
            arm_file = f

    if diff_file is None or nor_file is None or arm_file is None:
        return None
    return {"diff": diff_file, "nor": nor_file, "arm": arm_file}


# ============================================================
# 4. ПРОВЕРКА СУЩЕСТВУЮЩИХ
# ============================================================

def is_combo_ready(class_name: str, texture_name: str, w: int, h: float) -> bool:
    """True, если все 3 PNG для комбинации уже есть."""
    subdir = f"w{w}_h{h:.2f}"
    output_dir = GEN_DIR / class_name / texture_name / subdir
    files = [
        output_dir / f"{texture_name}_diff_{subdir}.png",
        output_dir / f"{texture_name}_nor_gl_{subdir}.png",
        output_dir / f"{texture_name}_arm_{subdir}.png",
    ]
    return all(f.exists() for f in files)


# ============================================================
# 5. ОБРАБОТКА ОДНОЙ ТЕКСТУРЫ
# ============================================================

def process_texture(
    class_name: str,
    texture_name: str,
    texture_dir: Path,
    metadata_rows: list,
    errors: list,
    on_combo_done,
) -> tuple[int, int, int]:
    """Возвращает (успех, ошибки, пропущено)."""
    paths = find_texture_files(texture_dir)
    if paths is None:
        errors.append({
            "class": class_name, "texture": texture_name,
            "w": None, "h": None, "stage": "find_files",
            "message": (
                f"не найдены 3 исходных PNG. Содержимое: "
                f"{[p.name for p in texture_dir.glob('*')]}"
            ),
            "combos_lost": COMBOS_PER_TEXTURE,
        })
        for _ in range(COMBOS_PER_TEXTURE):
            on_combo_done()
        return 0, COMBOS_PER_TEXTURE, 0

    success = 0
    failed = 0
    skipped = 0

    for w in WEATHERING_LEVELS:
        for h in HUMIDITY_LEVELS:
            subdir = f"w{w}_h{h:.2f}"
            output_dir = GEN_DIR / class_name / texture_name / subdir

            # Пропуск уже готовых
            if SKIP_EXISTING and is_combo_ready(class_name, texture_name, w, h):
                metadata_rows.append({
                    "class": class_name, "texture": texture_name,
                    "weathering": w, "humidity": h,
                    "diff_path": str(output_dir / f"{texture_name}_diff_{subdir}.png"),
                    "nor_path": str(output_dir / f"{texture_name}_nor_gl_{subdir}.png"),
                    "arm_path": str(output_dir / f"{texture_name}_arm_{subdir}.png"),
                })
                skipped += 1
                on_combo_done()
                continue

            try:
                modify_texture(
                    diff_path=paths["diff"],
                    nor_path=paths["nor"],
                    arm_path=paths["arm"],
                    w=w, h=h,
                    output_dir=output_dir,
                    texture_name=texture_name,
                )
                metadata_rows.append({
                    "class": class_name, "texture": texture_name,
                    "weathering": w, "humidity": h,
                    "diff_path": str(output_dir / f"{texture_name}_diff_{subdir}.png"),
                    "nor_path": str(output_dir / f"{texture_name}_nor_gl_{subdir}.png"),
                    "arm_path": str(output_dir / f"{texture_name}_arm_{subdir}.png"),
                })
                success += 1
            except Exception as e:
                failed += 1
                errors.append({
                    "class": class_name, "texture": texture_name,
                    "w": w, "h": h, "stage": "modify",
                    "message": f"{type(e).__name__}: {e}",
                    "combos_lost": 1,
                })
            finally:
                on_combo_done()

    return success, failed, skipped


# ============================================================
# 6. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def process_classes(classes: list[Path]) -> None:
    tasks: list[tuple[str, str, Path]] = []
    for class_dir in classes:
        for texture_dir in sorted(class_dir.iterdir()):
            if texture_dir.is_dir():
                tasks.append((class_dir.name, texture_dir.name, texture_dir))

    if not tasks:
        print("Нет текстур для обработки.")
        return

    total_combos = len(tasks) * COMBOS_PER_TEXTURE

    existing = load_existing_metadata()
    print(f"Уже в metadata.csv:  {len(existing)} строк")
    print(f"Текстур к обработке: {len(tasks)}")
    print(f"Комбинаций:          {total_combos}")
    print()

    new_rows: list[dict] = []
    errors: list[dict] = []
    success_combos = 0
    failed_combos = 0
    skipped_combos = 0
    interrupted = False
    start_time = time.time()

    pbar = tqdm(total=total_combos, unit="comb", desc="Генерация", ncols=100)

    def on_combo_done() -> None:
        pbar.update(1)

    try:
        for i, (class_name, texture_name, texture_dir) in enumerate(tasks):
            pbar.set_description(f"{class_name}/{texture_name}"[:50])
            s, f, sk = process_texture(
                class_name, texture_name, texture_dir,
                new_rows, errors, on_combo_done,
            )
            success_combos += s
            failed_combos += f
            skipped_combos += sk

            if PAUSE_BETWEEN_TEXTURES > 0 and i < len(tasks) - 1:
                time.sleep(PAUSE_BETWEEN_TEXTURES)
    except KeyboardInterrupt:
        interrupted = True
        print("\n\n[!] Прервано (Ctrl+C). Сохраняю результат...")
    finally:
        pbar.close()

    elapsed = time.time() - start_time

    merged = merge_metadata(existing, new_rows)
    save_metadata(merged)

    write_error_log(
        errors, len(tasks), total_combos,
        success_combos, failed_combos, skipped_combos,
        elapsed, interrupted, [c.name for c in classes],
    )
    print_summary(
        tasks_total=len(tasks),
        combos_total=total_combos,
        success=success_combos,
        failed=failed_combos,
        skipped=skipped_combos,
        errors=errors,
        elapsed=elapsed,
        interrupted=interrupted,
        metadata_total=len(merged),
    )


# ============================================================
# 7. METADATA — ЗАГРУЗКА / СЛИЯНИЕ / СОХРАНЕНИЕ
# ============================================================

def load_existing_metadata() -> list:
    if not METADATA_PATH.exists():
        return []
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception as e:
        print(f"[warn] Не удалось прочитать metadata.csv: {e}")
        return []


def merge_metadata(existing: list, new_rows: list) -> list:
    """Объединяет old и new. Новые перетирают старые по ключу (class,texture,w,h)."""
    by_key: dict = {}
    for r in existing:
        key = (r["class"], r["texture"], str(r["weathering"]), f"{float(r['humidity']):.2f}")
        by_key[key] = r
    for r in new_rows:
        key = (r["class"], r["texture"], str(r["weathering"]), f"{float(r['humidity']):.2f}")
        by_key[key] = r
    return list(by_key.values())


def save_metadata(rows: list) -> None:
    if not rows:
        print("metadata: пусто, файл не записан")
        return
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "class", "texture", "weathering", "humidity",
        "diff_path", "nor_path", "arm_path",
    ]
    with open(METADATA_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 8. ЛОГ И СВОДКА
# ============================================================

def write_error_log(
    errors, tasks_total, combos_total,
    success, failed, skipped, elapsed, interrupted, classes,
) -> None:
    ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ERROR_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("=== Отчёт о генерации датасета ===\n")
        f.write(f"Время:            {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Классы:           {classes}\n")
        f.write(f"Статус:           {'ПРЕРВАНО (Ctrl+C)' if interrupted else 'завершено'}\n")
        f.write(f"Время выполнения: {elapsed:.1f} с\n")
        f.write(f"Всего текстур:    {tasks_total}\n")
        f.write(f"Всего комбинаций: {combos_total}\n")
        f.write(f"Успешно:          {success}\n")
        f.write(f"Пропущено (уже есть): {skipped}\n")
        f.write(f"Не сгенерировано: {failed}\n")
        f.write(f"Записей в логе:   {len(errors)}\n\n")

        if not errors:
            f.write("Ошибок нет.\n")
            return

        f.write(f"--- Список проблем ({len(errors)}) ---\n\n")
        for i, e in enumerate(errors, 1):
            loc = f"{e['class']}/{e['texture']}"
            if e["w"] is not None:
                loc += f"  w={e['w']} h={e['h']:.2f}"
            f.write(f"[{i}] {loc}\n")
            f.write(f"    stage:   {e['stage']}\n")
            f.write(f"    message: {e['message']}\n")
            lost = e.get("combos_lost", 1)
            if lost > 1:
                f.write(f"    потеряно комбинаций: {lost}\n")
            f.write("\n")


def print_summary(
    tasks_total, combos_total, success, failed, skipped,
    errors, elapsed, interrupted, metadata_total,
) -> None:
    print()
    print("=" * 60)
    if interrupted:
        print("  ПРОГОН ПРЕРВАН (Ctrl+C) — сохранено частично")
    else:
        print("  ГОТОВО")
    print("=" * 60)
    print(f"  Текстур обработано:        {tasks_total}")
    print(f"  Комбинаций всего:          {combos_total}")
    print(f"  Успешно:                   {success}")
    print(f"  Пропущено (уже есть):      {skipped}")
    print(f"  Ошибок:                    {failed}")
    print(f"  Записей в логе:            {len(errors)}")
    print(f"  Время:                     {elapsed:.1f} с")
    print()
    print(f"  ВСЕГО строк в metadata.csv: {metadata_total}")
    print(f"  Результат:  {GEN_DIR}")
    print(f"  Таблица:    {METADATA_PATH}")
    print(f"  Лог ошибок: {ERROR_LOG_PATH}")

    if not errors:
        print()
        print("  Ошибок нет.")
        return

    print()
    print(f"  Первые {CONSOLE_ERROR_TAIL} из {len(errors)}:")
    for e in errors[:CONSOLE_ERROR_TAIL]:
        loc = f"{e['class']}/{e['texture']}"
        if e["w"] is not None:
            loc += f" w={e['w']} h={e['h']:.2f}"
        print(f"    [{e['stage']}] {loc}: {e['message']}")


# ============================================================
# 9. ТОЧКА ВХОДА
# ============================================================

if __name__ == "__main__":
    chosen = ask_class()
    process_classes(chosen)