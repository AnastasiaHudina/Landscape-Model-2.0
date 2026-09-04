import struct
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
import joblib   # для сохранения scaler
from tqdm import tqdm

# ------------------------------
# 1. ЗАГРУЗКА ДАННЫХ
# ------------------------------
print("Загрузка данных...")
X = np.load("data/X_stars.npy")   # (количество примеров, 7)
y = np.load("data/Y_stars.npy")   # (количество примеров, 1) - brightness

print(f"Размер X: {X.shape}, размер y: {y.shape}")

y = y.reshape(-1, 1)   # теперь форма (N, 1)
print(f"Размер y после reshape: {y.shape}")

# ------------------------------
# 2. НОРМАЛИЗАЦИЯ ВХОДНЫХ ПРИЗНАКОВ
# ------------------------------
# Важно: признаки имеют разные масштабы (f1 ~ 0.3-0.8, t ~ 0-8, base ~ 0-2 и т.д.)
# Нормализация ускоряет сходимость и улучшает качество.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Сохраним scaler, чтобы потом использовать в test_on_hdr.py
os.makedirs("model", exist_ok=True)
joblib.dump(scaler, "model/scaler.pkl")
print("Scaler сохранён в model/scaler.pkl")

# ------------------------------
# 3. РАЗДЕЛЕНИЕ НА ОБУЧЕНИЕ И ВАЛИДАЦИЮ (80/20)
# ------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Обучающая выборка: {X_train.shape[0]} примеров")
print(f"Валидационная выборка: {X_val.shape[0]} примеров")

# Преобразуем в тензоры PyTorch (тип float32)
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)

# ------------------------------
# 4. ОПРЕДЕЛЕНИЕ МОДЕЛИ MLP
# ------------------------------
class StarMLP(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64, output_dim=1):
        super(StarMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)   # первый слой
        self.relu = nn.ReLU()                         # функция активации
        self.fc2 = nn.Linear(hidden_dim, output_dim)  # выходной слой (линейный)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = StarMLP()
print(model)

# ------------------------------
# 5. НАСТРОЙКА ОБУЧЕНИЯ
# ------------------------------
criterion = nn.MSELoss()                # функция потерь (среднеквадратичная ошибка)
optimizer = optim.Adam(model.parameters(), lr=0.001)   # оптимизатор

epochs = 150
batch_size = 256   # можно увеличить, если памяти хватает

# Создаём DataLoader для пакетной подачи данных
train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
val_dataset = torch.utils.data.TensorDataset(X_val_t, y_val_t)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Списки для записи ошибок
train_losses = []
val_losses = []

# ------------------------------
# 6. ЦИКЛ ОБУЧЕНИЯ
# ------------------------------
print("Начинаем обучение...")
for epoch in range(epochs):
    # ---- ОБУЧЕНИЕ ----
    model.train()
    epoch_train_loss = 0.0
    num_batches = len(train_loader)

    # Ручной прогресс-бар (обновляется каждые 10 батчей)
    for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
        optimizer.zero_grad()           # обнуляем градиенты
        predictions = model(batch_x)    # прямой проход
        loss = criterion(predictions, batch_y)
        loss.backward()                 # обратный проход (вычисление градиентов)
        optimizer.step()                # обновление весов
        epoch_train_loss += loss.item() * batch_x.size(0)

        # Выводим прогресс каждые 10 батчей или в конце эпохи
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == num_batches:
            progress = (batch_idx + 1) / num_batches * 100
            print(f"\rEpoch {epoch+1}/{epochs} [Train] {progress:.1f}% | loss={loss.item():.6f}", end="")

    print()  # переводим строку после завершения эпохи
    epoch_train_loss /= len(train_loader.dataset)
    train_losses.append(epoch_train_loss)

    # ВАЛИДАЦИЯ
    model.eval()
    epoch_val_loss = 0.0
    with torch.no_grad():               # отключаем вычисление градиентов (экономия памяти)
        for batch_x, batch_y in val_loader:
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            epoch_val_loss += loss.item() * batch_x.size(0)
    epoch_val_loss /= len(val_loader.dataset)
    val_losses.append(epoch_val_loss)

    # Вывод прогресса каждые 10 эпох
    if (epoch + 1) % 10 == 0:
        print(f"Эпоха {epoch+1}/{epochs} | Train Loss: {epoch_train_loss:.6f} | Val Loss: {epoch_val_loss:.6f}")

print("Обучение завершено!")

# ------------------------------
# 7. ПОСТРОЕНИЕ ГРАФИКА ОШИБКИ
# ------------------------------
plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
plt.plot(range(1, epochs+1), val_losses, label='Val Loss')
plt.xlabel('Эпоха')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid(True)
plt.title('Кривая обучения')
os.makedirs("model", exist_ok=True)
plt.savefig('model/loss_curve.png')
plt.show()
print("График сохранён в model/loss_curve.png")

# ------------------------------
# 8. СОХРАНЕНИЕ МОДЕЛИ
# ------------------------------
torch.save(model.state_dict(), "model/star_model.pth")
print("Модель сохранена в model/star_model.pth")

# ------------------------------
# 9. ЭКСПОРТ ВЕСОВ (ДЛЯ ТЕКСТУРЫ В GODOT)
# ------------------------------
def export_weights_to_binary_and_texture(model, scaler):
    # Извлекаем параметры
    W1 = model.fc1.weight.detach().cpu().numpy()  # (64, 6)
    b1 = model.fc1.bias.detach().cpu().numpy()    # (64,)
    W2 = model.fc2.weight.detach().cpu().numpy()  # (1, 64)
    b2 = model.fc2.bias.detach().cpu().numpy()    # (1,)
    mean = scaler.mean_.astype(np.float32)         # (6,)
    scale = scaler.scale_.astype(np.float32)       # (6,)

    # Сохраняем в бинарный файл (для чтения в Godot)
    with open("model/star_model_weights.bin", "wb") as f:
        f.write(struct.pack('i', 64))  # rows_W1
        f.write(struct.pack('i', 6))   # cols_W1
        f.write(W1.astype(np.float32).tobytes())
        f.write(b1.astype(np.float32).tobytes())
        f.write(struct.pack('i', 1))   # rows_W2
        f.write(struct.pack('i', 64))  # cols_W2
        f.write(W2.astype(np.float32).tobytes())
        f.write(b2.astype(np.float32).tobytes())
        f.write(mean.astype(np.float32).tobytes())
        f.write(scale.astype(np.float32).tobytes())

    # Создаём текстуру с весами (для шейдера)
    # Все веса упакуем в одномерный массив в порядке: W1_flat, b1, W2_flat, b2, mean, scale
    all_weights = np.concatenate([
        W1.flatten(),      # 384
        b1,                # 64
        W2.flatten(),      # 64
        b2,                # 1
        mean,              # 6
        scale              # 6
    ]).astype(np.float32)  # всего 384+64+64+1+6+6 = 525 чисел

    # Размеры текстуры: выберем ширину 32, высоту 17 (32*17=544 > 525)
    # Заполним лишнее нулями
    tex_width = 32
    tex_height = 17
    padded = np.zeros(tex_width * tex_height, dtype=np.float32)
    padded[:len(all_weights)] = all_weights

    # Сохраняем как .raw (бинарный) файл, который можно импортировать как текстуру в Godot
    with open("model/weights_texture.raw", "wb") as f:
        f.write(padded.tobytes())

    print("Веса экспортированы в model/star_model_weights.bin и model/weights_texture.raw")

# ВЫЗЫВАЕМ ЭКСПОРТ ПОСЛЕ ОБУЧЕНИЯ
export_weights_to_binary_and_texture(model, scaler)
print("Все файлы сохранены. Можно копировать model/ в проект Godot.")