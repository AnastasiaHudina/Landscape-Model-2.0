#Выполняется в гугл колабе

# ===== Ячейка 1 =====
!pip install gdown -q

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# ===== Ячейка 2 =====
FILE_ID = "1CQ1V5f-6NvCnO0R5y3oY_o0hHewqRTwX"   # <-- ID файла
hdr_filename = "qwantani_moon_noon_puresky_2k.hdr"

!gdown --id {FILE_ID} -O {hdr_filename}

if not os.path.exists(hdr_filename):
    raise FileNotFoundError("Не удалось скачать файл. Проверьте, что доступ к файлу открыт «Всем, у кого есть ссылка».")
print("Файл успешно загружен в среду Colab.")

# ===== Ячейка 3 =====
def load_hdr(filename):
    img = cv2.imread(filename, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Не удалось загрузить {filename}")
    return img.astype(np.float32)

def luminance_bgr(bgr):
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def detect_stars(img_bgr, max_area=5, contrast_thresh=0.02, min_bright=0.1, bg_sigma=25):
    L = luminance_bgr(img_bgr)
    bg = cv2.GaussianBlur(L, (0, 0), sigmaX=bg_sigma)
    contrast = L - bg
    contrast[contrast < 0] = 0
    mask = (contrast > contrast_thresh) & (L > min_bright)
    mask = mask.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    stars = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area <= max_area:
            cx = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2.0
            cy = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2.0
            comp_mask = (labels == i)
            mean_color = img_bgr[comp_mask].mean(axis=0)
            stars.append({
                'centroid': (cx, cy),
                'area': area,
                'mean_color': mean_color,
                'mask': comp_mask
            })
    return stars

def dim_stars(img_bgr, star_list, bg_sigma=25):
    bg_bgr = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=bg_sigma)
    result = img_bgr.copy()
    for star in star_list:
        result[star['mask']] = bg_bgr[star['mask']]
    return result

def simple_tonemap(hdr_img, gamma=2.2):
    tonemapped = hdr_img / (hdr_img + 1.0)
    tonemapped = np.clip(tonemapped ** (1.0 / gamma), 0, 1)
    return (tonemapped * 255).astype(np.uint8)

def mark_stars(ldr_img, star_list, color=(0, 0, 255), radius=5):
    out = ldr_img.copy()
    for star in star_list:
        cx, cy = star['centroid']
        cv2.circle(out, (int(round(cx)), int(round(cy))), radius, color, thickness=2)
    return out

def save_stars_dataset(star_list, filename='stars.csv'):
    rows = []
    for s in star_list:
        b, g, r = s['mean_color']
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        rows.append({
            'x': s['centroid'][0],
            'y': s['centroid'][1],
            'area': s['area'],
            'luminance': lum,
            'R': r,
            'G': g,
            'B': b
        })
    pd.DataFrame(rows).to_csv(filename, index=False)
    print(f"Датасет сохранён в {filename}")

# ===== Ячейка 4 =====
# НАСТРОЙКИ
MAX_STAR_AREA = 5
CONTRAST_THRESHOLD = 0.02
MIN_BRIGHTNESS = 0.1
BG_SIGMA = 25   # для 2К изображения можно попробовать 30–40

img = load_hdr(hdr_filename)
print(f"Размер изображения: {img.shape}")

# ЧЕРТА ГОРИЗОНТА
# 0.6 означает, что обрабатывается только верхние 45% изображения
# Чтобы опустить черту ниже, изменить на 0.7, поднять выше - на 0.5
HORIZON_Y = int(img.shape[0] * 0.45)

stars = detect_stars(img, max_area=MAX_STAR_AREA,
                     contrast_thresh=CONTRAST_THRESHOLD,
                     min_bright=MIN_BRIGHTNESS,
                     bg_sigma=BG_SIGMA)
print(f"Найдено звёзд ДО отсечения горизонта: {len(stars)}")

# ОТСЕКАЕМ ЗВЕЗДЫ НИЖЕ ЧЕРТЫ
filtered_stars = [star for star in stars if star['centroid'][1] < HORIZON_Y]
print(f"Звёзд ПОСЛЕ отсечения горизонта (остались только выше черты): {len(filtered_stars)}")
stars = filtered_stars # Используем обновленный список

img_dimmed = dim_stars(img, stars, bg_sigma=BG_SIGMA)

ldr_orig = simple_tonemap(img)
ldr_dimmed = simple_tonemap(img_dimmed)
ldr_marked = mark_stars(ldr_orig, stars)

# Сохраняем картинки
cv2.imwrite('original_tm.png', ldr_orig)
cv2.imwrite('stars_marked.png', ldr_marked)
cv2.imwrite('stars_dimmed.png', ldr_dimmed)

# Показываем
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(ldr_orig, cv2.COLOR_BGR2RGB))
plt.title('Original (tone-mapped)')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(ldr_marked, cv2.COLOR_BGR2RGB))
plt.title('Stars detected')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(ldr_dimmed, cv2.COLOR_BGR2RGB))
plt.title('Stars dimmed')
plt.axis('off')

plt.tight_layout()
plt.show()

# ===== Ячейка 5 =====
# Если нужен CSV с координатами и цветом
save_stars_dataset(stars, 'stars_qwantani.csv')

from google.colab import files
files.download('stars_marked.png')

# ===== Ячейка 6 =====
from google.colab import files
files.download('stars_dimmed.png')

# ===== Ячейка 7 =====
from google.colab import files
files.download('original_tm.png')