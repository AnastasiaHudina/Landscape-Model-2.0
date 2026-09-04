import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random
import os
import csv
from PIL import Image

# ==============================
# 1. КОНФИГУРАЦИЯ (МЕДЛЕННОЕ МЕРЦАНИЕ)
# ==============================
RESOLUTION = 1024
NUM_STARS = 500
NUM_FRAMES = 120
SIGMA = 0.85  # Оставляем фиксированным для сохранения качества
FREQ_RANGE = (0.3, 0.8)
SECOND_FREQ_RANGE = (0.05, 0.15)


# ==============================
# 2. ГЕНЕРАЦИЯ ЗВЁЗД
# ==============================
def generate_magic_stars(num_stars):
    stars = []
    for _ in range(num_stars):
        boost = random.uniform(0.5, 2.0) #было
        #boost = random.uniform(1.2, 3.0)
        clusters = []
        for _ in range(random.randint(5, 10)):
            clusters.append((random.uniform(0.1, 0.9), random.uniform(0.1, 0.9)))
        if random.random() < 0.6:
            cx, cy = random.choice(clusters)
            x = cx + random.gauss(0, 0.05)
            y = cy + random.gauss(0, 0.05)
            x = max(0.02, min(0.98, x))
            y = max(0.02, min(0.98, y))
        else:
            x = random.uniform(0.02, 0.98)
            y = random.uniform(0.02, 0.98)
        if random.random() < 0.05:
            base = random.uniform(1.5, 2.5)
        else:
            base = np.random.lognormal(mean=-0.5, sigma=0.8)
            base = min(base, 1.0)
        f1 = random.uniform(FREQ_RANGE[0], FREQ_RANGE[1])
        f2 = random.uniform(SECOND_FREQ_RANGE[0], SECOND_FREQ_RANGE[1])
        phase1 = random.uniform(0, 2 * np.pi)
        phase2 = random.uniform(0, 2 * np.pi)
        color_choice = random.random()
        if color_choice < 0.30:
            color = 'blue'
        elif color_choice < 0.50:
            color = 'gold'
        else:
            color = 'white'

        # Размер звезды для соответствия будущему CSV
        area = random.randint(1, 5)

        star = {
            'x': x, 'y': y, 'base': base,
            'f1': f1, 'f2': f2,
            'boost': boost,
            'ph1': phase1, 'ph2': phase2,
            'color': color,
            'area': area  # Просто храним, но не влияем на рендер
        }
        stars.append(star)
    return stars


# ==============================
# 3. ФУНКЦИЯ ЯРКОСТИ
# ==============================
def compute_magic_brightness(star, t):
    val1 = 0.5 + 0.5 * np.sin(2 * np.pi * star['f1'] * t + star['ph1'])
    val2 = 0.5 + 0.5 * np.sin(2 * np.pi * star['f2'] * t + star['ph2'])
    val = val1 * val2
    val = val ** 0.7
    val = 0.05 + 0.95 * val
    val = star['base'] * val * star['boost']
    val = min(val, 2.0)
    return val


# ==============================
# 4. РЕНДЕРИНГ КАДРА
# ==============================
def render_frame_magic(stars, t, resolution, sigma):
    frame = np.zeros((resolution, resolution, 3), dtype=np.float32)
    for star in stars:
        brightness = compute_magic_brightness(star, t)
        if brightness < 0.001:
            continue
        white = np.array([1.0, 1.0, 1.0])
        color_strength = 0.25
        color_name = star.get('color', 'white')
        if color_name == 'blue':
            tint = np.array([0.7, 0.8, 1.0])
        elif color_name == 'gold':
            tint = np.array([1.0, 0.8, 0.5])
        else:
            tint = white
        if color_name != 'white':
            color_vec = white * (1 - color_strength) + tint * color_strength
        else:
            color_vec = white
        cx = star['x'] * resolution
        cy = star['y'] * resolution
        # Жесткий радиус на основе фиксированной sigma
        radius = int(3 * sigma + 1)
        x0 = int(max(0, cx - radius))
        x1 = int(min(resolution, cx + radius + 1))
        y0 = int(max(0, cy - radius))
        y1 = int(min(resolution, cy + radius + 1))
        for py in range(y0, y1):
            for px in range(x0, x1):
                dx = px - cx
                dy = py - cy
                dist2 = dx * dx + dy * dy
                weight = np.exp(-dist2 / (2 * sigma * sigma))
                frame[py, px] += brightness * weight * color_vec
    np.clip(frame, 0.0, 1.0, out=frame)
    return frame


# ==============================
# 5. СОЗДАНИЕ ДАННЫХ
# ==============================
print("Генерация волшебных звёзд...")
stars = generate_magic_stars(NUM_STARS)
print(f"Создано {len(stars)} звёзд.")
#times = np.linspace(0, 16, NUM_FRAMES)   # два периода
times = np.linspace(0, 16, NUM_FRAMES * 2)   # 240 кадров
print("Рендеринг кадров...")
frames = []
for i, t in enumerate(times):
    frame = render_frame_magic(stars, t, RESOLUTION, SIGMA)
    frames.append(frame)
    if (i + 1) % 20 == 0:
        print(f"  Кадр {i + 1}/{NUM_FRAMES}")
frames.append(frames[0])   # дублируем первый кадр

# ==============================
# 6. ВИЗУАЛИЗАЦИЯ
# ==============================
print("Запуск анимации...")
fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
ax.set_xticks([])
ax.set_yticks([])
im = ax.imshow(frames[0], vmin=0, vmax=1, origin='lower', interpolation='bilinear')


def update(frame_idx):
    im.set_array(frames[frame_idx])
    return [im]


ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=80, blit=False)

# Сохраняем анимацию в GIF (writer='pillow' использует PIL, который у вас уже импортирован)
os.makedirs("data", exist_ok=True)
# Сохраняем гифку с loop=0 (бесконечное повторение)
#ani.save('data/stars_animation.gif', writer='pillow', fps=12, loop=0) # не работает????
ani.save('data/stars_animation.gif', writer='pillow', fps=12)
print("Гифка сохранена в файл 'stars_animation.gif'")

plt.show()

# ==============================
# 7. СОХРАНЕНИЕ ДАТАСЕТА (upd: теперь по звёздам, а не по пикселям)
# ==============================
TRAIN_RESOLUTION = RESOLUTION


def save_dataset(frames, times, stars):
    print("\nНачинаю конвертацию кадров в датасет (попиксельно по звездам)...")

    X_list = []
    y_list = []

    total_examples = len(stars) * len(times)
    print(f"  Всего звёзд: {len(stars)}")
    print(f"  Всего кадров: {len(times)}")
    print(f"  Итого примеров для MLP: {total_examples}")

    for t_idx, t in enumerate(times):
        frame = frames[t_idx]
        for star in stars:
            # Нормированные координаты и параметры (ВСЁ В X)
            x_norm = star['x']
            y_norm = star['y']
            base = star['base']
            area = star['area']

            # Вход сети: [x, y, t, base_intensity, area]
            #X_list.append([x_norm, y_norm, t, base, area])

            # Входные признаки: sin1, cos1, sin2, cos2, base, area
            sin1 = np.sin(2 * np.pi * star['f1'] * t + star['ph1'])
            cos1 = np.cos(2 * np.pi * star['f1'] * t + star['ph1'])
            sin2 = np.sin(2 * np.pi * star['f2'] * t + star['ph2'])
            cos2 = np.cos(2 * np.pi * star['f2'] * t + star['ph2'])
            X_list.append([sin1, cos1, sin2, cos2, base, area])

            # Выход сети: Цвет звезды в этот момент времени (берем из кадра)
            px = int(round(x_norm * TRAIN_RESOLUTION))
            py = int(round(y_norm * TRAIN_RESOLUTION))
            px = min(max(px, 0), TRAIN_RESOLUTION - 1)
            py = min(max(py, 0), TRAIN_RESOLUTION - 1)

            #y_list.append(frame[py, px])
            rgb = frame[py, px]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]  # стандартная формула яркости
            y_list.append(lum)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    print(f"  Форма X: {X.shape} (примеры, [sin1, cos1, sin2, cos2, base, area])")
    print(f"  Форма y: {y.shape} (примеры, [яркость])")

    # Сохранение в .npy
    np.save("data/X_stars.npy", X)
    np.save("data/Y_stars.npy", y)
    print("Датасет сохранён в папку 'data/'")

    # Сохранение в единый CSV
    with open("data/stars_dataset.csv", "w", newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Заголовки: входные признаки + выходные каналы RGB
        writer.writerow(['sin1', 'cos1', 'sin2', 'cos2', 'base', 'area', 'brightness'])
        for i in range(len(X_list)):
            # Объединяем входной вектор и цвета в одну строку
            row = X_list[i] + [y_list[i]]
            writer.writerow(row)
    print("Датасет также сохранён в data/stars_dataset.csv")


if 'frames' in globals() and 'times' in globals():
    save_dataset(frames, times, stars)
else:
    print("Ошибка: переменные frames, times или stars не найдены.")


print("\nСкрипт завершён.")