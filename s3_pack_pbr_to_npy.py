"""
pack_pbr_to_npy.py — Упаковка PBR-текстур в .npy для обучения MLP.

Читает dataset/metadata.csv и для каждой записи:
    1. Загружает 3 PNG (diff, nor_gl, arm).
    2. Делает стратифицированную выборку пикселей (сетка 4×4).
    3. Формирует X_pbr (входы) и Y_pbr (выходы).
    4. Сохраняет итоговые массивы в dataset/npy/.

Структура выходов:
    dataset/npy/X_pbr.npy  — (N, 11) float32
    dataset/npy/Y_pbr.npy  — (N, 8) float32

X_pbr (11 значений):
    [x_norm, y_norm, material_onehot×5, humidity, weathering_onehot×3]

Y_pbr (8 значений):
    [albedo_rgb, normal_xyz, roughness, metalness]

Также создаёт dataset/pack_errors.log — отчёт обо ВСЕХ проблемах.

Зависимости:
    tqdm — для progress bar.

Литература:
    McConnell, S. (2004). Code Complete (2nd ed.) — разделение
    library/driver, обработка ошибок.
    Python docs — csv, pathlib, numpy.
"""

import csv
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Импорт load_texture из скрипта модификации
from s1_modify_texture import load_texture


# ============================================================
# 1. КОНСТАНТЫ
# ============================================================

PROJECT_ROOT = Path(__file__).parent
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
NPY_DIR = PROJECT_ROOT / "dataset" / "npy"
ERROR_LOG_PATH = PROJECT_ROOT / "dataset" / "pack_errors.log"

# Сколько пикселей берём с каждой текстуры (по 32 из каждой ячейки 4×4)
PIXELS_PER_TEXTURE = 512

# Размер сетки для стратифицированной выборки
STRAT_GRID = 4

# Seed для воспроизводимости выборки
RANDOM_SEED = 42


# ============================================================
# 2. МАППИНГ КЛАССОВ
# ============================================================

def build_class_map(metadata_path: Path) -> dict:
    """
    Строит маппинг {имя_класса: индекс} на основе уникальных классов
    в metadata.csv. Индексы — по алфавиту, стабильные между запусками.
    """
    classes = set()
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            classes.add(row["class"])
    sorted_classes = sorted(classes)
    return {name: i for i, name in enumerate(sorted_classes)}


# ============================================================
# 3. СТРАТИФИЦИРОВАННАЯ ВЫБОРКА
# ============================================================

def stratified_sample_indices(H: int, W: int, n_pixels: int, rng) -> list:
    """
    Возвращает список (y, x) — стратифицированная выборка пикселей.

    Текстура делится на сетку STRAT_GRID × STRAT_GRID ячеек.
    Из каждой ячейки берётся n_pixels // (STRAT_GRID²) случайных пикселей.

    Зачем: обычная случайная выборка может собрать все пиксели в одном
    углу. Сетка гарантирует равномерное покрытие всей текстуры.
    """
    grid = STRAT_GRID
    cell_h = H // grid
    cell_w = W // grid
    n_cells = grid * grid
    per_cell = n_pixels // n_cells
    remainder = n_pixels - per_cell * n_cells

    indices = []
    for cy in range(grid):
        for cx in range(grid):
            n_take = per_cell
            if cy == grid - 1 and cx == grid - 1:
                n_take += remainder
            for _ in range(n_take):
                y = cy * cell_h + rng.integers(0, cell_h)
                x = cx * cell_w + rng.integers(0, cell_w)
                indices.append((y, x))
    return indices


# ============================================================
# 4. ОБРАБОТКА ОДНОЙ СТРОКИ METADATA
# ============================================================

def process_row(row: dict, class_map: dict, rng) -> tuple:
    """
    Обрабатывает одну строку metadata.csv.

    Возвращает (x_rows, y_rows, error_message):
        x_rows: (n_pixels, 11) float32 или None
        y_rows: (n_pixels, 8)  float32 или None
        error_message: str или None

    Если ошибка — оба массива None, а error_message содержит причину.
    """
    diff_path = Path(row["diff_path"])
    nor_path = Path(row["nor_path"])
    arm_path = Path(row["arm_path"])

    # Проверка существования
    for p in (diff_path, nor_path, arm_path):
        if not p.exists():
            return None, None, f"нет файла: {p}"

    # Загрузка
    try:
        diff = load_texture(diff_path)   # (H, W, 3) RGB [0, 1]
        nor = load_texture(nor_path)     # (H, W, 3) RGB [0, 1]
        arm = load_texture(arm_path)     # (H, W, 3) RGB [0, 1]
    except Exception as e:
        return None, None, f"ошибка загрузки: {type(e).__name__}: {e}"

    H, W = diff.shape[:2]

    # Проверка совпадения размеров
    if nor.shape[:2] != (H, W) or arm.shape[:2] != (H, W):
        return None, None, (
            f"размеры не совпадают: diff={diff.shape[:2]}, "
            f"nor={nor.shape[:2]}, arm={arm.shape[:2]}"
        )

    # Разделение ARM: R=AO, G=Roughness, B=Metalness
    rough = arm[:, :, 1]   # G
    metal = arm[:, :, 2]   # B

    # Декодирование normal: [0, 1] → [-1, 1]
    normal_xyz = nor * 2.0 - 1.0

    # Стратифицированная выборка
    indices = stratified_sample_indices(H, W, PIXELS_PER_TEXTURE, rng)

    # Параметры из metadata
    class_name = row["class"]
    if class_name not in class_map:
        return None, None, f"неизвестный класс: {class_name}"
    class_idx = class_map[class_name]
    w = int(row["weathering"])
    h = float(row["humidity"])

    # Готовим массивы
    n = len(indices)
    x_rows = np.zeros((n, 11), dtype=np.float32)
    y_rows = np.zeros((n, 8), dtype=np.float32)

    for k, (y, x) in enumerate(indices):
        # X-вектор
        x_rows[k, 0] = x / (W - 1)          # x_norm [0, 1]
        x_rows[k, 1] = y / (H - 1)          # y_norm [0, 1]
        x_rows[k, 2 + class_idx] = 1.0      # one-hot material
        x_rows[k, 7] = h                     # humidity
        x_rows[k, 8 + w] = 1.0              # one-hot weathering

        # Y-вектор
        y_rows[k, 0:3] = diff[y, x]         # albedo RGB [0, 1]
        y_rows[k, 3:6] = normal_xyz[y, x]   # normal XYZ [-1, 1]
        y_rows[k, 6] = rough[y, x]          # roughness
        y_rows[k, 7] = metal[y, x]          # metalness

    return x_rows, y_rows, None


# ============================================================
# 5. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def pack_all() -> None:
    """
    Читает metadata.csv, обрабатывает все строки, сохраняет
    X_pbr.npy и Y_pbr.npy в dataset/npy/.
    """
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Нет metadata.csv: {METADATA_PATH}\n"
            f"Сначала запусти generate_dataset.py."
        )

    # 1. Чтение metadata.csv
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("metadata.csv пуст.")
        return

    # 2. Маппинг классов
    class_map = build_class_map(METADATA_PATH)
    print(f"Классы ({len(class_map)}):")
    for name, idx in class_map.items():
        print(f"  [{idx}] {name}")
    print()

    # 3. Инициализация
    rng = np.random.default_rng(RANDOM_SEED)
    X_list = []
    Y_list = []
    errors = []
    start_time = time.time()

    total_rows = len(rows)
    total_expected = total_rows * PIXELS_PER_TEXTURE

    # 4. Progress bar
    pbar = tqdm(
        total=total_rows,
        unit="tex",
        desc="Упаковка",
        ncols=100,
    )

    # 5. Основной проход
    interrupted = False
    try:
        for i, row in enumerate(rows):
            label = f"{row['class']}/{row['texture']}"
            pbar.set_description(label[:50])

            x_rows, y_rows, err = process_row(row, class_map, rng)
            if err is not None:
                errors.append({
                    "idx": i,
                    "class": row["class"],
                    "texture": row["texture"],
                    "w": row["weathering"],
                    "h": row["humidity"],
                    "message": err,
                })
            else:
                X_list.append(x_rows)
                Y_list.append(y_rows)

            pbar.update(1)
    except KeyboardInterrupt:
        interrupted = True
        print("\n\n[!] Прервано (Ctrl+C). Сохраняю то, что успело собраться...")
    finally:
        pbar.close()

    # 6. Склейка массивов
    if not X_list:
        print("Не удалось собрать ни одного примера.")
        write_error_log(errors, total_rows, 0, 0, 0)
        return

    X_pbr = np.concatenate(X_list, axis=0)   # (N, 11)
    Y_pbr = np.concatenate(Y_list, axis=0)   # (N, 8)

    # 7. Сохранение
    NPY_DIR.mkdir(parents=True, exist_ok=True)
    np.save(NPY_DIR / "X_pbr.npy", X_pbr)
    np.save(NPY_DIR / "Y_pbr.npy", Y_pbr)

    elapsed = time.time() - start_time

    # 8. Логи и итоги
    write_error_log(errors, total_rows, X_pbr.shape[0], X_pbr.shape[1], elapsed)
    print_summary(
        total_rows=total_rows,
        total_expected=total_expected,
        X_shape=X_pbr.shape,
        Y_shape=Y_pbr.shape,
        errors=errors,
        elapsed=elapsed,
        interrupted=interrupted,
    )


# ============================================================
# 6. ЛОГ ОШИБОК
# ============================================================

def write_error_log(
    errors: list,
    total_rows: int,
    n_samples: int,
    n_features: int,
    elapsed: float,
) -> None:
    """Пишет dataset/pack_errors.log — полный отчёт об упаковке."""
    ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(ERROR_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("=== Отчёт об упаковке PBR-датасета ===\n")
        f.write(f"Время:            {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Всего строк CSV:  {total_rows}\n")
        f.write(f"Успешно:          {total_rows - len(errors)}\n")
        f.write(f"Ошибок:           {len(errors)}\n")
        f.write(f"Примеров собрано: {n_samples}\n")
        f.write(f"Признаков (X):    {n_features}\n")
        f.write(f"Время выполнения: {elapsed:.1f} с\n")
        f.write("\n")

        if not errors:
            f.write("Ошибок нет.\n")
            return

        f.write(f"--- Список ошибок ({len(errors)}) ---\n\n")
        for i, e in enumerate(errors, 1):
            f.write(
                f"[{i}] {e['class']}/{e['texture']} "
                f"w={e['w']} h={e['h']}\n"
            )
            f.write(f"    {e['message']}\n\n")


# ============================================================
# 7. ИТОГОВАЯ СВОДКА
# ============================================================

def print_summary(
    total_rows: int,
    total_expected: int,
    X_shape: tuple,
    Y_shape: tuple,
    errors: list,
    elapsed: float,
    interrupted: bool,
) -> None:
    print()
    print("=" * 60)
    if interrupted:
        print("  УПАКОВКА ПРЕРВАНА (Ctrl+C) — сохранено частично")
    else:
        print("  УПАКОВКА ЗАВЕРШЕНА")
    print("=" * 60)
    print(f"  Всего строк в metadata.csv:  {total_rows}")
    print(f"  Успешно:                     {total_rows - len(errors)}")
    print(f"  Ошибок:                      {len(errors)}")
    print(f"  Ожидалось примеров:          {total_expected}")
    print(f"  Собрано примеров:            {X_shape[0]}")
    print(f"  X_pbr shape:                 {X_shape}")
    print(f"  Y_pbr shape:                 {Y_shape}")
    print(f"  Время:                       {elapsed:.1f} с")
    print()
    print(f"  X_pbr: {NPY_DIR / 'X_pbr.npy'}")
    print(f"  Y_pbr: {NPY_DIR / 'Y_pbr.npy'}")
    print(f"  Лог:   {ERROR_LOG_PATH}")

    if errors:
        print()
        print(f"  Первые 10 ошибок:")
        for e in errors[:10]:
            print(
                f"    [{e['class']}/{e['texture']} w={e['w']} h={e['h']}] "
                f"{e['message']}"
            )
        if len(errors) > 10:
            print(f"    ... и ещё {len(errors) - 10}. Полный список в логе.")


# ============================================================
# 8. ТОЧКА ВХОДА
# ============================================================

if __name__ == "__main__":
    pack_all()