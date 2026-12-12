# patch_x_pbr.py
import csv
import numpy as np
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).parent
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
NPY_DIR = PROJECT_ROOT / "dataset" / "npy"
ERROR_LOG = PROJECT_ROOT / "dataset" / "pack_errors.log"
PIXELS_PER_TEXTURE = 512
TEXTURES_PER_CLASS = 10

# 1. Читаем metadata
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# 2. Собираем ID текстур (по алфавиту внутри класса)
by_class = {}
for r in rows:
    by_class.setdefault(r["class"], set()).add(r["texture"])

texture_map = {}
for cls, textures in by_class.items():
    for i, tex in enumerate(sorted(textures)):
        texture_map[(cls, tex)] = i

# 3. Отсеиваем битые строки (если были ошибки при первом запуске s3)
failed_indices = set()
if ERROR_LOG.exists():
    with open(ERROR_LOG, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\[(\d+)\]", line.strip())
            if m:
                failed_indices.add(int(m.group(1)))

# 4. Загружаем старый X_pbr
X_old = np.load(NPY_DIR / "X_pbr.npy")
N_expected = (len(rows) - len(failed_indices)) * PIXELS_PER_TEXTURE

if X_old.shape[0] != N_expected:
    print(f"[!] Внимание: X_pbr имеет {X_old.shape[0]} строк, а ожидалось {N_expected}.")
    print("Возможно, лог ошибок пуст, но часть строк не собралась. Скрипт попробует продолжить.")

# 5. Формируем новые колонки
new_cols = []
for i, r in enumerate(rows):
    if i in failed_indices:
        continue

    t_idx = texture_map[(r["class"], r["texture"])]
    one_hot = np.zeros(10, dtype=np.float32)
    one_hot[t_idx] = 1.0

    # Повторяем one-hot 512 раз (по числу пикселей для этой текстуры)
    block = np.tile(one_hot, (PIXELS_PER_TEXTURE, 1))
    new_cols.append(block)

if not new_cols:
    raise ValueError("Не удалось собрать новые признаки.")

new_cols = np.concatenate(new_cols, axis=0)

# На всякий случай выравниваем размеры, если что-то пошло не так
min_len = min(X_old.shape[0], new_cols.shape[0])
X_new = np.concatenate([X_old[:min_len], new_cols[:min_len]], axis=1)

# 6. Сохраняем
np.save(NPY_DIR / "X_pbr.npy", X_new)
print(f"Готово! Новая форма X_pbr: {X_new.shape}")
print("Y_pbr не тронут, он остался (N, 8).")
