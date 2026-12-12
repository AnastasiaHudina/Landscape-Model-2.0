"""
generate_lighting.py — Генерация непрерывного датасета освещения.

Создаёт ТРИ файла:
    dataset/lighting.csv        — таблица (для просмотра и Godot)
    dataset/npy/X_light.npy     — входы MLP lighting-головы (sin/cos)
    dataset/npy/Y_light.npy     — выходы MLP lighting-головы (7 значений)

Модель освещения основана на аналитической модели неба Preetham et al. (1999),
упрощённой для реального времени (Hoffmann & Preetham, 2002).

Особенность: ночь сделана короткой. Параметр DAY_FRACTION определяет,
какую долю времени суток занимает день. Остальное — ночь.
"""

import csv
import numpy as np
from pathlib import Path

# ============================================================
# 1. КОНСТАНТЫ
# ============================================================

PROJECT_ROOT = Path(__file__).parent
LIGHTING_CSV_PATH = PROJECT_ROOT / "dataset" / "lighting.csv"
NPY_DIR = PROJECT_ROOT / "dataset" / "npy"

# Количество временных точек (96 = каждые 15 минут)
NUM_TIME_STEPS = 96

# Доля цикла, когда солнце находится над горизонтом (от 0.0 до 1.0).
# 0.8 = 80% времени день, 20% ночь.
DAY_FRACTION = 0.8 

# Ключевые точки времени и цвета неба (RGB, 0..1)
# Интерполяция между ними даёт плавный переход цвета
KEY_TIMES = np.array([0.00, 0.20, 0.27, 0.40, 0.50, 0.60, 0.73, 0.80, 1.00])
KEY_SKY_COLORS = np.array([
    [0.02, 0.03, 0.08],  # 0.00 — глубокая ночь
    [0.04, 0.05, 0.12],  # 0.20 — предрассветные сумерки (мягкий фиолетовый)
    [0.65, 0.50, 0.40],  # 0.27 — рассвет (вместо кислотного оранжевого — пыльный персиковый)
    [0.50, 0.55, 0.65],  # 0.40 — утро (мягкий голубой)
    [0.35, 0.50, 0.75],  # 0.50 — полдень (вместо ярко-синего — спокойный небесный)
    [0.55, 0.50, 0.50],  # 0.60 — после полудня (нейтральный теплый)
    [0.75, 0.45, 0.35],  # 0.73 — закат (приглушенный красно-оранжевый, а не алый)
    [0.12, 0.10, 0.18],  # 0.80 — послезакатные сумерки
    [0.02, 0.03, 0.08],  # 1.00 — глубокая ночь
])

'''
#прошлые цвета
KEY_SKY_COLORS = np.array([
    [0.02, 0.03, 0.08],  # 0.00 — ночь
    [0.05, 0.05, 0.15],  # 0.20 — предрассветные сумерки
    [0.90, 0.55, 0.35],  # 0.27 — рассвет
    [0.60, 0.60, 0.70],  # 0.40 — утро
    [0.40, 0.60, 0.90],  # 0.50 — полдень
    [0.70, 0.55, 0.50],  # 0.60 — после полудня
    [0.95, 0.45, 0.25],  # 0.73 — закат
    [0.15, 0.10, 0.25],  # 0.80 — послезакатные сумерки
    [0.02, 0.03, 0.08],  # 1.00 — ночь
])
'''

# ============================================================
# 2. ФУНКЦИИ МОДЕЛИ ОСВЕЩЕНИЯ
# ============================================================

def compute_angle(time: float) -> float:
    """
    Перераспределяет время так, чтобы день занимал DAY_FRACTION цикла.
    
    Возвращает угол от 0 до 2*pi:
    - 0 ... pi — день (солнце над горизонтом).
    - pi ... 2pi — ночь (солнце под горизонтом).
    """
    t_rise = 0.5 - DAY_FRACTION / 2.0
    t_set = 0.5 + DAY_FRACTION / 2.0
    
    if t_rise <= time <= t_set:
        # День: растягиваем на угол от 0 до pi
        return np.pi * (time - t_rise) / DAY_FRACTION
    else:
        # Ночь: сжимаем в угол от pi до 2pi
        if time > t_set:
            t_night = time - t_set
        else:
            t_night = time + (1.0 - t_set)
        
        return np.pi + np.pi * t_night / (1.0 - DAY_FRACTION)


def sun_direction(time: float) -> np.ndarray:
    """
    Направление на солнце (Hoffmann & Preetham, 2002).
    """
    angle = compute_angle(time)
    # Азимут: от -pi/2 (восток) до pi/2 (запад)
    azimuth = angle - np.pi / 2
    
    # Высота: синусоида
    raw_elevation = np.sin(angle)

    # Сжимаем ночную часть: если синус отрицательный, уменьшаем его в 5 раз
    if raw_elevation >= 0:
        elevation = raw_elevation
    else:
        elevation = raw_elevation * 0.2

    # Перевод сферических координат в декартовы
    x = np.cos(elevation) * np.sin(azimuth)
    y = np.sin(elevation)
    z = np.cos(elevation) * np.cos(azimuth)
    return np.array([x, y, z])


def sky_color(time: float) -> np.ndarray:
    """
    Цвет неба (RGB). Интерполяция ключевых цветов (Preetham et al., 1999).
    """
    r = np.interp(time, KEY_TIMES, KEY_SKY_COLORS[:, 0])
    g = np.interp(time, KEY_TIMES, KEY_SKY_COLORS[:, 1])
    b = np.interp(time, KEY_TIMES, KEY_SKY_COLORS[:, 2])
    return np.array([r, g, b])


def sun_intensity(time: float) -> float:
    """
    Интенсивность солнца. Max в полдень, 0 ночью.
    """
    angle = compute_angle(time)
    raw_elevation = np.sin(angle)
    
    if raw_elevation > 0:
        return raw_elevation
    else:
        return 0.0


def time_to_sincos(time: float) -> np.ndarray:
    """
    Преобразует время [0, 1] в пару sin/cos для MLP.
    """
    angle = 2.0 * np.pi * time
    return np.array([np.sin(angle), np.cos(angle)])


# ============================================================
# 3. ГЕНЕРАЦИЯ ДАТАСЕТА
# ============================================================

def generate_lighting_dataset() -> None:
    print(f"Генерация датасета освещения ({NUM_TIME_STEPS} точек)...")
    print(f"Доля дня: {DAY_FRACTION*100:.0f}%")

    rows = []
    X_light_list = []
    Y_light_list = []

    for i in range(NUM_TIME_STEPS):
        time = (i + 0.5) / NUM_TIME_STEPS

        sky = sky_color(time)
        sun_dir = sun_direction(time)
        sun_int = sun_intensity(time)

        # --- CSV-строка ---
        rows.append({
            "time": time,
            "sky_r": sky[0], "sky_g": sky[1], "sky_b": sky[2],
            "sun_x": sun_dir[0], "sun_y": sun_dir[1], "sun_z": sun_dir[2],
            "sun_intensity": sun_int,
        })

        # --- Векторы для .npy ---
        x_light = time_to_sincos(time)
        y_light = np.concatenate([sky, sun_dir, [sun_int]])

        X_light_list.append(x_light)
        Y_light_list.append(y_light)

    # ---- Сохранение CSV ----
    LIGHTING_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "time", "sky_r", "sky_g", "sky_b",
        "sun_x", "sun_y", "sun_z", "sun_intensity",
    ]
    with open(LIGHTING_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV: {LIGHTING_CSV_PATH} ({len(rows)} строк)")

    # ---- Сохранение NPY ----
    NPY_DIR.mkdir(parents=True, exist_ok=True)
    X_light = np.array(X_light_list, dtype=np.float32)
    Y_light = np.array(Y_light_list, dtype=np.float32)

    np.save(NPY_DIR / "X_light.npy", X_light)
    np.save(NPY_DIR / "Y_light.npy", Y_light)
    print(f"  X_light: {X_light.shape}  {NPY_DIR / 'X_light.npy'}")
    print(f"  Y_light: {Y_light.shape}  {NPY_DIR / 'Y_light.npy'}")
    print("Готово.")


# ============================================================
# 4. ТОЧКА ВХОДА
# ============================================================

if __name__ == "__main__":
    generate_lighting_dataset()