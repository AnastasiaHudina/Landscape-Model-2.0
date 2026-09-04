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
OUT_VIDEO = "hdr_animation_glow.mp4"   # новое имя

NUM_FRAMES = 120
TIME_START = 0
TIME_END = 8
TIMES = np.linspace(TIME_START, TIME_END, NUM_FRAMES)

# РАЗМЕРЫ ИЗОБРАЖЕНИЯ
RESIZE_SCALE = 1.0    # можно уменьшить для скорости, но пока 1.0

# НАСТРОЙКА МЕРЦАНИЯ
GAIN = 2.0                # усиление предсказанного цвета
USE_RANDOM_COLOR = True   # True – случайный цвет, False – цвет из CSV

# Параметры гауссова пятна (можно уменьшить для точечности)
SIGMA_MIN = 0.35
SIGMA_MAX = 0.65          # диапазон адаптивной сигмы (зависит от area и luminance)
#SIGMA_MIN = 0.08
#SIGMA_MAX = 0.2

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
for path in [HDR_PATH, CSV_PATH, MODEL_PATH, SCALER_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")
print("Все файлы найдены.")

# ------------------------------
# ЗАГРУЗКА HDR
# ------------------------------
print("Загрузка HDR...")
hdr_full = load_hdr(HDR_PATH)
height_full, width_full = hdr_full.shape[:2]
print(f"Исходный размер HDR: {width_full}x{height_full}")

# Опционально уменьшаем, если RESIZE_SCALE != 1.0
if RESIZE_SCALE != 1.0:
    TARGET_WIDTH = int(width_full * RESIZE_SCALE)
    TARGET_HEIGHT = int(height_full * RESIZE_SCALE)
    TARGET_HEIGHT = (TARGET_HEIGHT // 2) * 2
    hdr = cv2.resize(hdr_full, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)
else:
    hdr = hdr_full.copy()
height, width = hdr.shape[:2]
print(f"Рабочий размер: {width}x{height}")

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

# Масштабируем координаты, если размер изменился
scale_x = width / width_full
scale_y = height / height_full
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

    # Адаптивная сигма (зависит от area и luminance)
    lum_norm = star['luminance'] / max_lum
    area_norm = (star['area'] - 1) / 4.0
    mix = 0.5 * area_norm + 0.5 * lum_norm
    star['sigma'] = SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * mix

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
        # Используем нормализованный luminance (base), умноженный на коэффициент для усиления
        vec = [sin1, cos1, sin2, cos2, star['luminance'] * 1.5, star['area']]
        inputs.append(vec)
    return np.array(inputs, dtype=np.float32)

# ------------------------------
# ГЕНЕРАЦИЯ КАДРОВ (без затемнения)
# ------------------------------
print("Генерация кадров...")
frames_rgb = []

for frame_idx, t in enumerate(TIMES):
    progress = (frame_idx + 1) / NUM_FRAMES * 100
    print(f"\r  Кадр {frame_idx+1}/{NUM_FRAMES} ({progress:.1f}%)", end="")

    # Предсказания MLP
    inputs = prepare_inputs(stars_real, t)
    inputs_scaled = scaler.transform(inputs)
    inputs_t = torch.tensor(inputs_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred_colors = model(inputs_t).cpu().numpy()

    if frame_idx % 20 == 0:
        print(f"\n  [DEBUG] Кадр {frame_idx}, t={t:.3f}, MLP первой звезды: {pred_colors[0,0]:.4f}")

    # Копируем оригинальный HDR (без затемнения)
    frame = hdr.copy()

    # Рисуем свечение поверх
    for i, star in enumerate(stars_real):
        cx = star['centroid'][0]
        cy = star['centroid'][1]

        # Яркость от MLP
        brightness = pred_colors[i, 0] * GAIN
        brightness = np.clip(brightness, 0, 1)
        brightness = brightness ** 0.5   # дополнительный контраст

        if USE_RANDOM_COLOR:
            base_color = star['base_color']
        else:
            base_color = np.array([star['R'], star['G'], star['B']])
            if np.max(base_color) > 1.0:
                base_color = base_color / 255.0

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
                weight = np.exp(-dist2 / (2 * sigma_star * sigma_star)) #** 2.0
                frame[py, px] += weight * color

    np.clip(frame, 0, None, out=frame)

    # Tone mapping
    ldr_frame = simple_tonemap(frame)
    ldr_rgb = cv2.cvtColor(ldr_frame, cv2.COLOR_BGR2RGB)
    frames_rgb.append(ldr_rgb)

print("\nСохранение видео...")
imageio.mimsave(OUT_VIDEO, frames_rgb, fps=12)
print(f"Видео сохранено в {OUT_VIDEO}")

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