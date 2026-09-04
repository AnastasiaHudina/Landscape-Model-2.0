import cv2
import numpy as np
import os
import time

# Вспомогательные функции
def load_hdr(filename):
    """Загружает HDR-изображение как float32 RGB."""
    print("  Загрузка HDR...")
    img = cv2.imread(filename, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Не удалось загрузить {filename}")
    print(f"  Размер: {img.shape}")
    return img.astype(np.float32)

def luminance_bgr(bgr):
    """Вычисляет яркость (люминанс) по формуле ITU-R BT.709."""
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def detect_stars(img_bgr, max_area=5, contrast_thresh=0.02, min_bright=0.1, bg_sigma=25):
    """
    Детектирует звёзды на HDR-изображении.
    Возвращает список словарей с информацией о каждой звезде.
    """
    print("  Детекция звёзд...")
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
    print(f"  Найдено звёзд: {len(stars)}")
    return stars

def dim_stars(img_bgr, star_list, bg_sigma=25):
    """Заменяет пиксели звёзд на значение фона (размытое изображение)."""
    print("  Затемнение звёзд...")
    bg_bgr = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=bg_sigma)
    result = img_bgr.copy()
    total = len(star_list)
    for idx, star in enumerate(star_list):
        result[star['mask']] = bg_bgr[star['mask']]
        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            print(f"    Обработано {idx+1} из {total} звёзд")
    print("  Затемнение завершено.")
    return result

def simple_tonemap(hdr_img, gamma=2.2):
    """Простой тональный оператор (Reinhard: L/(L+1) с гамма-коррекцией)."""
    print("  Тональное сжатие для PNG...")
    tonemapped = hdr_img / (hdr_img + 1.0)
    tonemapped = np.clip(tonemapped ** (1.0 / gamma), 0, 1)
    return (tonemapped * 255).astype(np.uint8)

# Основная часть
if __name__ == "__main__":
    start_time = time.time()
    print("=== ЗАПУСК СКРИПТА ОБРАБОТКИ HDR ===")

    # Параметры (можно менять!!)
    MAX_STAR_AREA = 20 #5
    CONTRAST_THRESHOLD = 0.02
    MIN_BRIGHTNESS = 0.1
    BG_SIGMA = 40 #25               # для 2К изображения можно увеличить до 30–40
    HORIZON_Y_FRACTION = 0.50 #0.45   # доля высоты от верха (изначально: 0.45 = верхние 45%)

    # Имя файла (должен лежать в той же папке, что и скрипт)
    hdr_filename = "qwantani_moon_noon_puresky_2k.hdr"

    if not os.path.exists(hdr_filename):
        raise FileNotFoundError(f"Файл {hdr_filename} не найден в текущей папке.")

    # Загрузка HDR
    img = load_hdr(hdr_filename)

    # Черта горизонта (отсекаем нижнюю часть)
    HORIZON_Y = int(img.shape[0] * HORIZON_Y_FRACTION)
    print(f"  Горизонт установлен на Y = {HORIZON_Y} (верхние {HORIZON_Y_FRACTION*100:.0f}% изображения)")

    # Детекция звёзд
    stars = detect_stars(img, max_area=MAX_STAR_AREA,
                         contrast_thresh=CONTRAST_THRESHOLD,
                         min_bright=MIN_BRIGHTNESS,
                         bg_sigma=BG_SIGMA)

    # Фильтрация по горизонту
    print("  Фильтрация звёзд по горизонту...")
    filtered_stars = [s for s in stars if s['centroid'][1] < HORIZON_Y]
    print(f"  Оставлено звёзд после фильтрации: {len(filtered_stars)} из {len(stars)}")
    stars = filtered_stars

    # Затемняем найденные звёзды
    img_dimmed = dim_stars(img, stars, bg_sigma=BG_SIGMA)

    # Сохранение результата
    print("  Сохранение результатов...")
    # HDR (сохраняет динамический диапазон)
    cv2.imwrite('NEW_dimmed.hdr', img_dimmed)
    print("  Сохранён dimmed.hdr")

    # Тонально сжатый PNG для визуального просмотра
    ldr_dimmed = simple_tonemap(img_dimmed)
    cv2.imwrite('NEW_dimmed.png', ldr_dimmed)
    print("  Сохранён dimmed.png")

    elapsed = time.time() - start_time
    print(f"=== ОБРАБОТКА ЗАВЕРШЕНА ЗА {elapsed:.2f} СЕКУНД ===")