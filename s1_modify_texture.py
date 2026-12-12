"""
modify_texture.py — Модификация PBR-текстур для датасета магистерской диссертации.

Тема: «Нейросетевая генерация PBR-материалов и параметров освещения
для динамического ландшафта в реальном времени».

Скрипт применяет к одной исходной PBR-текстуре две группы модификаций:
    1. Выветривание (weathering) — 3 уровня: 0, 1, 2.
    2. Влажность (humidity) — 4 уровня: 0.0, 0.33, 0.67, 1.0.

Воспроизводимость: используется детерминированный seed (число 42),
вычисляемый через MD5-хэш от (texture_name, w, h). Это гарантирует,
что при повторных запусках получаются идентичные PNG-файлы.

Входные данные: три PNG-карты от PolyHaven (2K):
    - <name>_diff_2k.png    — albedo (RGB)
    - <name>_nor_gl_2k.png  — normal map (OpenGL)
    - <name>_arm_2k.png     — AO / Roughness / Metalness, упакованные в RGB

Выходные данные: три PNG-карты той же структуры, но с модификациями.
Имена выходных файлов включают имя текстуры и параметры w, h, например
для текстуры muddy_tracks_2k:
    muddy_tracks_2k_diff_w2_h0.00.png
    muddy_tracks_2k_nor_gl_w2_h0.00.png
    muddy_tracks_2k_arm_w2_h0.00.png

ВАЖНО про каналы:
    ARM-текстура: R = AO, G = Roughness, B = Metalness.
    Normal map:   R = X-компонента, G = Y-компонента, B = Z-компонента (GL).

    OpenCV по умолчанию читает PNG в порядке BGR, поэтому в скрипте
    все изображения сразу конвертируются в RGB и обратно при сохранении.

Литература:
    [1] Haddan et al. (2025). Generative Detail Enhancement for Physically
        Based Materials. SIGGRAPH. arXiv:2502.13994.
    [2] Burley, B. (2012). Physically-Based Shading at Disney. SIGGRAPH.
    [3] Cigolle et al. (2014). A Survey of Efficient Representations for
        Independent Unit Vectors. JCGT.
    [4] Perlin, K. (1985). An Image Synthesizer. SIGGRAPH.
    [5] Wei & Levoy (2000). Fast Texture Synthesis using Tree-structured
        Vector Quantization. SIGGRAPH.
    [6] Gonzalez & Woods (2018). Digital Image Processing (4th ed.).
    [7] McConnell, S. (2004). Code Complete (2nd ed.).
    [8] Musgrave, Kolb, Mace (1989). The Synthesis and Rendering of Eroded
        Fractal Terrains. SIGGRAPH. — метод ridged noise для трещин.
    [9] Dorsey et al. (1999). Design and Simulation of Opera Lighting.
        SIGGRAPH. — старение меняет все каналы одновременно.
"""

import hashlib
import random
import cv2
import numpy as np
from pathlib import Path


# ============================================================
# 1. КОНСТАНТЫ
# ============================================================

PROJECT_ROOT = Path(__file__).parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
GEN_DIR = PROJECT_ROOT / "dataset" / "generated"

HUMIDITY_LEVELS = [0.0, 0.33, 0.67, 1.0]
WEATHERING_LEVELS = [0, 1, 2]

# --- Коэффициенты силы трещин по каналам ---
CRACK_STRENGTH_BASE = 0.15
CRACK_ALBEDO_DARKEN = 0.30
CRACK_AO_DARKEN = 0.40
CRACK_NORMAL_DEPTH = 0.50

# --- База для seed (число 42 — красивое, произвольное) ---
SEED_BASE = 42


# ============================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def make_seed(texture_name: str, w: int, h: float) -> int:
    """
    Детерминированный seed по (texture_name, w, h).

    Используем MD5-хэш: одинаковый вход → одинаковый seed → одинаковый
    шум → идентичные PNG при повторных запусках.
    """
    seed_str = f"{SEED_BASE}_{texture_name}_{w}_{h:.2f}"
    digest = hashlib.md5(seed_str.encode("utf-8")).hexdigest()
    return int(digest, 16) % (2**32)


def load_texture(path: Path) -> np.ndarray:
    """
    Загружает PNG и возвращает массив float32 в диапазоне [0, 1].

    Используем np.fromfile + cv2.imdecode вместо cv2.imread,
    потому что cv2.imread не умеет работать с кириллицей в пути
    на Windows (OpenCV issue #4290).
    """
    try:
        file_bytes = np.fromfile(str(path), dtype=np.uint8)
    except OSError as e:
        raise FileNotFoundError(f"Не удалось прочитать файл: {path} ({e})")

    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Не удалось декодировать PNG: {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def save_texture(img: np.ndarray, path: Path) -> None:
    """
    Сохраняет массив float32 [0, 1] как PNG uint8.

    Используем cv2.imencode + tofile вместо cv2.imwrite,
    потому что cv2.imwrite не умеет работать с кириллицей в пути
    на Windows (OpenCV issue #14947).
    """
    img = np.clip(img, 0.0, 1.0)
    img_uint8 = (img * 255.0).round().astype(np.uint8)
    img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)

    path.parent.mkdir(parents=True, exist_ok=True)

    success, buffer = cv2.imencode(".png", img_bgr)
    if not success:
        raise IOError(f"Не удалось закодировать PNG: {path}")

    buffer.tofile(str(path))


def gaussian_blur_wrap(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    Гауссово размытие с wrap-режимом (бесшовное).

    Обходит ограничение OpenCV: BORDER_WRAP не поддерживается для
    одноканальных 2D-массивов (OpenCV issue #10585).
    """
    if sigma <= 0:
        return img.copy()

    pad = int(np.ceil(3 * sigma))

    if img.ndim == 2:
        top = img[-pad:, :]
        bottom = img[:pad, :]
        padded = np.concatenate([top, img, bottom], axis=0)

        left = padded[:, -pad:]
        right = padded[:, :pad]
        padded = np.concatenate([left, padded, right], axis=1)
    else:
        top = img[-pad:, :, :]
        bottom = img[:pad, :, :]
        padded = np.concatenate([top, img, bottom], axis=0)

        left = padded[:, -pad:, :]
        right = padded[:, :pad, :]
        padded = np.concatenate([left, padded, right], axis=1)

    blurred = cv2.GaussianBlur(
        padded, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101
    )

    if img.ndim == 2:
        return blurred[pad:-pad, pad:-pad]
    else:
        return blurred[pad:-pad, pad:-pad, :]


def generate_cracks(shape: tuple, strength: float) -> np.ndarray:
    """
    Генерирует карту трещин [0, 1] через ridged noise.
    Литература: [8] Musgrave et al. (1989), SIGGRAPH.
    """
    if strength <= 0:
        return np.zeros(shape, dtype=np.float32)

    noise = np.random.randn(*shape).astype(np.float32)
    noise = gaussian_blur_wrap(noise, sigma=8.0)

    ridges = 1.0 - np.abs(noise)

    r_min = ridges.min()
    r_max = ridges.max()
    ridges = (ridges - r_min) / (r_max - r_min + 1e-8)

    cracks = np.clip((ridges - 0.5) * 4.0, 0.0, 1.0)
    cracks = gaussian_blur_wrap(cracks, sigma=1.0)

    return (cracks * strength).astype(np.float32)


def decode_normal(normal_img: np.ndarray) -> np.ndarray:
    """PNG-нормаль [0, 1] -> вектор [-1, 1]. n = 2 * pixel - 1."""
    return normal_img * 2.0 - 1.0


def encode_normal(n: np.ndarray) -> np.ndarray:
    """Вектор [-1, 1] -> PNG [0, 1]. Нормализует каждый вектор."""
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-8, 1.0, norm)
    n = n / norm
    return (n + 1.0) * 0.5


# ============================================================
# 3. ВЫВЕТРИВАНИЕ (WEATHERING)
# ============================================================

def weather_albedo(
    albedo: np.ndarray, w: int, cracks: np.ndarray | None = None
) -> np.ndarray:
    """Обесцвечивание + пятнистость + затемнение в трещинах."""
    if w == 0:
        return albedo.copy()

    gray = albedo.mean(axis=-1, keepdims=True)
    t = 0.15 * w
    desat = albedo * (1.0 - t) + gray * t

    noise = np.random.randn(*albedo.shape[:2]).astype(np.float32)
    noise = gaussian_blur_wrap(noise, 2.0)
    noise = noise[:, :, np.newaxis] * 0.04 * w

    result = desat + noise

    if cracks is not None:
        result = result - cracks[:, :, np.newaxis] * CRACK_ALBEDO_DARKEN

    return np.clip(result, 0.0, 1.0)


def weather_roughness(rough: np.ndarray, w: int) -> np.ndarray:
    if w == 0:
        return rough.copy()
    result = rough + 0.15 * w
    return np.clip(result, 0.0, 1.0)


def weather_metalness(metal: np.ndarray, w: int) -> np.ndarray:
    if w == 0:
        return metal.copy()
    result = metal * (1.0 - 0.1 * w)
    return np.clip(result, 0.0, 1.0)


def weather_ao(
    ao: np.ndarray, w: int, cracks: np.ndarray | None = None
) -> np.ndarray:
    if w == 0:
        return ao.copy()
    result = ao + 0.05 * w
    if cracks is not None:
        result = result - cracks * CRACK_AO_DARKEN
    return np.clip(result, 0.0, 1.0)


def weather_normal(
    normal_img: np.ndarray, w: int, cracks: np.ndarray | None = None
) -> np.ndarray:
    if w == 0:
        return normal_img.copy()

    n = decode_normal(normal_img)

    sigma = 0.5 * w
    nx = gaussian_blur_wrap(n[:, :, 0], sigma)
    ny = gaussian_blur_wrap(n[:, :, 1], sigma)

    scratch = np.random.randn(*n.shape[:2], 2).astype(np.float32) * 0.05 * w
    nx = nx + scratch[:, :, 0]
    ny = ny + scratch[:, :, 1]

    nz_sq = 1.0 - nx ** 2 - ny ** 2
    nz = np.sqrt(np.clip(nz_sq, 0.0, 1.0))

    if cracks is not None:
        nz = nz - cracks * CRACK_NORMAL_DEPTH

    n_new = np.stack([nx, ny, nz], axis=-1)
    return encode_normal(n_new)


# ============================================================
# 4. ВЛАЖНОСТЬ (HUMIDITY)
# ============================================================

def humid_albedo(albedo: np.ndarray, h: float) -> np.ndarray:
    if h == 0:
        return albedo.copy()
    result = albedo * (1.0 - 0.4 * h)
    return np.clip(result, 0.0, 1.0)


def humid_roughness(rough: np.ndarray, h: float) -> np.ndarray:
    if h == 0:
        return rough.copy()
    result = rough * (1.0 - 0.6 * h)
    return np.clip(result, 0.0, 1.0)


def humid_normal(normal_img: np.ndarray, h: float) -> np.ndarray:
    if h == 0:
        return normal_img.copy()

    n = decode_normal(normal_img)
    sigma = 1.0 * h

    nx = gaussian_blur_wrap(n[:, :, 0], sigma)
    ny = gaussian_blur_wrap(n[:, :, 1], sigma)

    nz_sq = 1.0 - nx ** 2 - ny ** 2
    nz = np.sqrt(np.clip(nz_sq, 0.0, 1.0))

    n_new = np.stack([nx, ny, nz], axis=-1)
    return encode_normal(n_new)


# ============================================================
# 5. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def modify_texture(
    diff_path: Path,
    nor_path: Path,
    arm_path: Path,
    w: int,
    h: float,
    output_dir: Path,
    texture_name: str,
) -> None:
    """
    Применяет weathering (w) и humidity (h) к одной текстуре.

    В начале функции устанавливается детерминированный seed,
    зависящий от (texture_name, w, h). Это гарантирует
    воспроизводимость: одинаковые входные параметры → идентичные PNG.
    """
    # 0. Детерминированный seed ДО любых np.random вызовов
    seed = make_seed(texture_name, w, h)
    np.random.seed(seed)
    random.seed(seed)

    # 1. Загрузка
    diff = load_texture(diff_path)
    nor = load_texture(nor_path)
    arm = load_texture(arm_path)

    # 2. Разделение ARM
    ao = arm[:, :, 0]       # R = AO
    rough = arm[:, :, 1]    # G = Roughness
    metal = arm[:, :, 2]    # B = Metalness

    # 3. Маска трещин — генерируется один раз
    if w > 0:
        cracks = generate_cracks(
            diff.shape[:2], strength=CRACK_STRENGTH_BASE * w
        )
    else:
        cracks = None

    # 4. Weathering
    diff = weather_albedo(diff, w, cracks)
    rough = weather_roughness(rough, w)
    metal = weather_metalness(metal, w)
    ao = weather_ao(ao, w, cracks)
    nor = weather_normal(nor, w, cracks)

    # 5. Humidity
    diff = humid_albedo(diff, h)
    rough = humid_roughness(rough, h)
    nor = humid_normal(nor, h)

    # 6. Сборка ARM обратно
    arm_new = np.stack([ao, rough, metal], axis=-1)

    # 7. Сохранение
    output_dir.mkdir(parents=True, exist_ok=True)
    name_suffix = f"w{w}_h{h:.2f}"
    save_texture(diff, output_dir / f"{texture_name}_diff_{name_suffix}.png")
    save_texture(nor, output_dir / f"{texture_name}_nor_gl_{name_suffix}.png")
    save_texture(arm_new, output_dir / f"{texture_name}_arm_{name_suffix}.png")


# ============================================================
# 6. ТОЧКА ВХОДА (тест на одной текстуре)
# ============================================================

if __name__ == "__main__":
    TEST_CLASS = "5. Soil & Mud"
    TEST_TEXTURE = "muddy_tracks_2k"

    base_raw = RAW_DIR / TEST_CLASS / TEST_TEXTURE
    diff_path = base_raw / f"{TEST_TEXTURE.replace('_2k', '')}_diff_2k.png"
    nor_path = base_raw / f"{TEST_TEXTURE.replace('_2k', '')}_nor_gl_2k.png"
    arm_path = base_raw / f"{TEST_TEXTURE.replace('_2k', '')}_arm_2k.png"

    for p in (diff_path, nor_path, arm_path):
        if not p.exists():
            raise FileNotFoundError(f"Нет файла: {p}")

    print(f"Текстура: {TEST_TEXTURE}")
    print(f"Класс:    {TEST_CLASS}")
    print(f"Seed base: {SEED_BASE}")
    print(f"Всего комбинаций: {len(WEATHERING_LEVELS) * len(HUMIDITY_LEVELS)}")
    print()

    total = 0
    for w in WEATHERING_LEVELS:
        for h in HUMIDITY_LEVELS:
            output_dir = GEN_DIR / TEST_CLASS / TEST_TEXTURE / f"w{w}_h{h:.2f}"
            seed = make_seed(TEST_TEXTURE, w, h)
            print(f"  -> w={w}, h={h:.2f}: seed={seed}")

            modify_texture(
                diff_path, nor_path, arm_path,
                w=w, h=h,
                output_dir=output_dir,
                texture_name=TEST_TEXTURE,
            )
            total += 1

    print()
    print(f"Готово. Сгенерировано {total} комбинаций.")
    print(f"Проверь папку: {GEN_DIR / TEST_CLASS / TEST_TEXTURE}")