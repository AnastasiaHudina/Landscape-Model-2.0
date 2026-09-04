import numpy as np
import torch
import torch.nn as nn
import cv2
import pandas as pd
import os
import joblib
import random
import imageio
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ------------------------------
# ПУТИ И ПАРАМЕТРЫ
# ------------------------------
HDR_PATH = "qwantani_moon_noon_puresky_2k.hdr"
CSV_PATH = os.path.join("data from hdr", "stars_qwantani.csv")
MODEL_PATH = "model/star_model.pth"
SCALER_PATH = "model/scaler.pkl"
OUT_GIF = "test_animation.gif"

NUM_FRAMES = 120
TIME_START = 0
TIME_END = 8
TIMES = np.linspace(TIME_START, TIME_END, NUM_FRAMES)

DIM_RADIUS = 2        # радиус затемнения
RESIZE_SCALE = 1.0    # уменьшение разрешения для гифки

# НАСТРОЙКА МЕРЦАНИЯ
GAIN = 2.0                # усиление предсказанного цвета
USE_RANDOM_COLOR = True   # True – случайный цвет, False – цвет из CSV

SHOW_ANIMATION = True

# ------------------------------
# ФУНКЦИИ
# ------------------------------
def load_hdr(filename):
    img = cv2.imread(filename, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Не удалось загрузить {filename}")
    return img.astype(np.float32)

def simple_tonemap(hdr_img, gamma=2.2):
    tonemapped = hdr_img / (hdr_img + 1.0)
    tonemapped = np.clip(tonemapped ** (1.0 / gamma), 0, 1)
    return (tonemapped * 255).astype(np.uint8)

def get_local_background(img, x, y, radius=3):
    h, w = img.shape[:2]
    pixels = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            px = int(round(x + dx))
            py = int(round(y + dy))
            if 0 <= px < w and 0 <= py < h:
                pixels.append(img[py, px])
    if not pixels:
        return img[int(round(y)), int(round(x))]
    return np.mean(pixels, axis=0)

def dim_stars_local(img_bgr, stars, radius=3):
    result = img_bgr.copy()
    for star in stars:
        cx, cy = star['centroid']
        bg_color = get_local_background(img_bgr, cx, cy, radius)
        r = radius
        x0 = int(max(0, cx - r))
        x1 = int(min(img_bgr.shape[1], cx + r + 1))
        y0 = int(max(0, cy - r))
        y1 = int(min(img_bgr.shape[0], cy + r + 1))
        for py in range(y0, y1):
            for px in range(x0, x1):
                dx = px - cx
                dy = py - cy
                if dx * dx + dy * dy <= r * r:
                    result[py, px] = bg_color
    return result

def resize_frame(frame, scale=0.5):
    h, w = frame.shape[:2]
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

# ------------------------------
# МОДЕЛЬ
# ------------------------------
class StarMLP(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64, output_dim=1):
        super(StarMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# ------------------------------
# ПРОВЕРКА ФАЙЛОВ
# ------------------------------
for path in [CSV_PATH, MODEL_PATH, SCALER_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")
print("Все необходимые файлы найдены.")

# ------------------------------
# ЗАГРУЗКА HDR (закомментировано – вместо него создаём чёрный фон)
# ------------------------------
print("Загрузка HDR...")
hdr_full = load_hdr(HDR_PATH)
height_full, width_full = hdr_full.shape[:2]
print(f"Исходный размер HDR: {width_full}x{height_full}")

# Задаём размер фона (можно взять из CSV или задать вручную)
# Для совместимости с координатами из CSV лучше использовать размер, равный исходному HDR,
# но можно и произвольный – тогда координаты будут масштабироваться
# Берём размер 1024x512 (как в синтетической генерации) – при желании можно реальные размеры
#TARGET_WIDTH = 1024
#TARGET_HEIGHT = 512

# Берём реальные размеры
TARGET_WIDTH = width_full
TARGET_HEIGHT = height_full

height, width = TARGET_HEIGHT, TARGET_WIDTH
print(f"Размер чёрного фона: {width}x{height}")

# Создаём чёрный фон (float32, 3 канала)
hdr = np.zeros((height, width, 3), dtype=np.float32)

# Код уменьшения HDR
# TARGET_WIDTH = width_full
# TARGET_HEIGHT = height_full
# hdr = cv2.resize(hdr_full, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)
# height, width = hdr.shape[:2]
# print(f"Рабочий размер (для рендеринга): {width}x{height}")

# ------------------------------
# ЗАГРУЗКА CSV
# ------------------------------
print("Загрузка CSV...")
df = pd.read_csv(CSV_PATH)
print(f"Найдено {len(df)} звёзд.")

stars_real = []
for idx, row in df.iterrows():
    stars_real.append({
        'centroid': (row['x'], row['y']),
        'area': row['area'],
        'luminance': row['luminance'],
        'R': row['R'],
        'G': row['G'],
        'B': row['B']
    })

# Масштабируем координаты под новый размер (если он отличается от исходного HDR)
# Если тот же размер, что и в HDR, то масштаб будет 1.0


scale_x = 1.0
scale_y = 1.0

# Если надо масштабировать относительно реального HDR, раскомментировать блок ниже и подставить width_full, height_full
# scale_x = TARGET_WIDTH / width_full
# scale_y = TARGET_HEIGHT / height_full

for star in stars_real:
    cx, cy = star['centroid']
    star['centroid'] = (cx * scale_x, cy * scale_y)

# ------------------------------
# ГЕНЕРАЦИЯ ПАРАМЕТРОВ
# ------------------------------
print("Генерация случайных параметров для звёзд...")
random.seed(42)

max_lum = max(s['luminance'] for s in stars_real)

for star in stars_real:
    seed = int(star['centroid'][0] * 10000 + star['centroid'][1] * 1000)
    rng = random.Random(seed)
    star['f1'] = rng.uniform(0.8, 1.5)
    star['f2'] = rng.uniform(0.2, 0.5)
    star['ph1'] = rng.uniform(0, 2 * np.pi)
    star['ph2'] = rng.uniform(0, 2 * np.pi)

    # Случайный цвет
    color_choice = rng.random()
    if color_choice < 0.30:
        star['base_color'] = np.array([0.7, 0.8, 1.0])   # голубой
    elif color_choice < 0.50:
        star['base_color'] = np.array([1.0, 0.8, 0.5])   # золотой
    else:
        star['base_color'] = np.array([1.0, 1.0, 1.0])   # белый

    # Индивидуальная сигма
    lum_norm = star['luminance'] / max_lum
    area_norm = (star['area'] - 1) / 4.0
    mix = 0.5 * area_norm + 0.5 * lum_norm
    sigma_min = 0.35
    sigma_max = 0.65
    star['sigma'] = sigma_min + (sigma_max - sigma_min) * mix

# ------------------------------
# ЗАГРУЗКА МОДЕЛИ
# ------------------------------
print("Загрузка модели и scaler...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = StarMLP()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
scaler = joblib.load(SCALER_PATH)

def prepare_inputs(stars, t):
    inputs = []
    for star in stars:
        sin1 = np.sin(2 * np.pi * star['f1'] * t + star['ph1'])
        cos1 = np.cos(2 * np.pi * star['f1'] * t + star['ph1'])
        sin2 = np.sin(2 * np.pi * star['f2'] * t + star['ph2'])
        cos2 = np.cos(2 * np.pi * star['f2'] * t + star['ph2'])
        vec = [sin1, cos1, sin2, cos2, star['luminance'] * 1.5, star['area']]
        inputs.append(vec)
    return np.array(inputs, dtype=np.float32)

# ------------------------------
# ГЕНЕРАЦИЯ КАДРОВ
# ------------------------------
print("Генерация кадров...")
frames_rgb = []

for frame_idx, t in enumerate(TIMES):
    progress = (frame_idx + 1) / NUM_FRAMES * 100
    print(f"\r  Кадр {frame_idx+1}/{NUM_FRAMES} ({progress:.1f}%)", end="")

    # Затемнение реальных звёзд
    # не используется
    # img_dimmed = dim_stars_local(hdr, stars_real, radius=DIM_RADIUS)
    # Вместо этого используем чёрный фон
    img_dimmed = np.zeros_like(hdr)

    # Предсказания
    inputs = prepare_inputs(stars_real, t)
    inputs_scaled = scaler.transform(inputs)
    inputs_t = torch.tensor(inputs_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred_colors = model(inputs_t).cpu().numpy()

    if frame_idx % 20 == 0:
        print(f"\n  [DEBUG] Кадр {frame_idx}, t={t:.3f}, цвет первой звезды: {pred_colors[0]}")

    # Рисование пятен на чёрном фоне
    frame = img_dimmed.copy()
    for i, star in enumerate(stars_real):
        cx = star['centroid'][0]
        cy = star['centroid'][1]

        brightness = pred_colors[i, 0] * GAIN
        brightness = np.clip(brightness, 0, 1)
        brightness = brightness ** 0.5   # дополнительный контраст

        if USE_RANDOM_COLOR:
            base_color = star['base_color']
        else:
            base_color = np.array([star['R'], star['G'], star['B']])

        color = base_color * brightness
        color = np.clip(color, 0, 1)

        sigma_star = star['sigma']
        radius = int(3 * sigma_star + 1)
        x0 = int(max(0, cx - radius))
        x1 = int(min(width, cx + radius + 1))
        y0 = int(max(0, cy - radius))
        y1 = int(min(height, cy + radius + 1))

        for py in range(y0, y1):
            for px in range(x0, x1):
                dx = px - cx
                dy = py - cy
                dist2 = dx*dx + dy*dy
                weight = np.exp(-dist2 / (2 * sigma_star * sigma_star))
                frame[py, px] += weight * color

    np.clip(frame, 0, None, out=frame)

    # Тонирование
    # ldr_frame = simple_tonemap(frame)
    # ldr_rgb = cv2.cvtColor(ldr_frame, cv2.COLOR_BGR2RGB)

    # Вместо тонирования – прямое преобразование в 8 бит (без сжатия динамического диапазона)
    ldr_rgb = np.clip(frame * 255, 0, 255).astype(np.uint8)
    frames_rgb.append(ldr_rgb)

print("\nСохранение анимации...")
# Сохраняем в GIF
imageio.mimsave(OUT_GIF, frames_rgb, fps=12)
# Сохранить в MP4
# imageio.mimsave('test_hdr_animation.mp4', frames_rgb, fps=12)
print(f"Анимация сохранена в {OUT_GIF}")

if SHOW_ANIMATION:
    print("Отображение анимации... (закройте окно для завершения)")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xticks([])
    ax.set_yticks([])
    im = ax.imshow(frames_rgb[0])
    def update(frame):
        im.set_array(frames_rgb[frame])
        return [im]
    ani = FuncAnimation(fig, update, frames=len(frames_rgb), interval=80, blit=False)
    plt.show()