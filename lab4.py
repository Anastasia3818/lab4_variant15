import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar100

# Папка для результатов
OUT = 'results'
os.makedirs(OUT, exist_ok=True)

# =========================================================
# 1. Загрузка и подготовка данных
# =========================================================
print("Загрузка CIFAR-100...")
(x_train_full, y_train_full), (x_test_full, y_test_full) = cifar100.load_data()

# Список классов CIFAR-100 (Keras, алфавитный порядок)
class_names = ['apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle',
               'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle',
               'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach',
               'couch', 'crab', 'crocodile', 'cup', 'dinosaur', 'dolphin', 'elephant', 'flatfish',
               'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard', 'lamp',
               'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle',
               'mountain', 'mouse', 'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree',
               'pear', 'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine', 'possum',
               'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea', 'seal', 'shark', 'shrew',
               'skunk', 'skyscraper', 'snail', 'snake', 'spider', 'squirrel', 'streetcar', 'sunflower',
               'sweet_pepper', 'table', 'tank', 'telephone', 'television', 'tiger', 'tractor',
               'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm']

# Индексы для варианта 15
idx_man = class_names.index('man')
idx_woman = class_names.index('woman')
idx_baby = class_names.index('baby')
idx_lobster = class_names.index('lobster')
idx_crocodile = class_names.index('crocodile')
idx_bus = class_names.index('bus')
idx_people = [class_names.index(x) for x in ['baby', 'boy', 'girl', 'man', 'woman']]

# --- Бинарная классификация: people vs all ---
y_train_bin = np.isin(y_train_full.flatten(), idx_people).astype(int).reshape(-1, 1)
y_test_bin = np.isin(y_test_full.flatten(), idx_people).astype(int).reshape(-1, 1)

# --- Многоклассовая классификация: man, woman, baby ---
indices_mc = [idx_man, idx_woman, idx_baby]
mask_mc_train = np.isin(y_train_full.flatten(), indices_mc)
mask_mc_test = np.isin(y_test_full.flatten(), indices_mc)
x_train_mc = x_train_full[mask_mc_train]
y_train_mc_raw = y_train_full[mask_mc_train]
x_test_mc = x_test_full[mask_mc_test]
y_test_mc_raw = y_test_full[mask_mc_test]

label_map_mc = {idx_man: 0, idx_woman: 1, idx_baby: 2}
y_train_mc = np.array([label_map_mc[y[0]] for y in y_train_mc_raw]).reshape(-1, 1)
y_test_mc = np.array([label_map_mc[y[0]] for y in y_test_mc_raw]).reshape(-1, 1)

# --- Многометочная классификация: lobster, crocodile, bus ---
indices_ml = [idx_lobster, idx_crocodile, idx_bus]
mask_ml_train = np.isin(y_train_full.flatten(), indices_ml)
mask_ml_test = np.isin(y_test_full.flatten(), indices_ml)
x_train_ml = x_train_full[mask_ml_train]
y_train_ml_raw = y_train_full[mask_ml_train]
x_test_ml = x_test_full[mask_ml_test]
y_test_ml_raw = y_test_full[mask_ml_test]

label_map_ml = {idx_lobster: 0, idx_crocodile: 1, idx_bus: 2}
y_train_ml = np.array([label_map_ml[y[0]] for y in y_train_ml_raw]).reshape(-1, 1)
y_test_ml = np.array([label_map_ml[y[0]] for y in y_test_ml_raw]).reshape(-1, 1)

# Нормализация
x_train_full_norm = x_train_full.astype('float32') / 255.0
x_test_full_norm = x_test_full.astype('float32') / 255.0
x_train_mc_norm = x_train_mc.astype('float32') / 255.0
x_test_mc_norm = x_test_mc.astype('float32') / 255.0
x_train_ml_norm = x_train_ml.astype('float32') / 255.0
x_test_ml_norm = x_test_ml.astype('float32') / 255.0

# Уплощение для классических ML методов
x_train_bin_flat = x_train_full_norm.reshape(len(x_train_full_norm), -1)
x_test_bin_flat = x_test_full_norm.reshape(len(x_test_full_norm), -1)
x_train_mc_flat = x_train_mc_norm.reshape(len(x_train_mc_norm), -1)
x_test_mc_flat = x_test_mc_norm.reshape(len(x_test_mc_norm), -1)
x_train_ml_flat = x_train_ml_norm.reshape(len(x_train_ml_norm), -1)
x_test_ml_flat = x_test_ml_norm.reshape(len(x_test_ml_norm), -1)

# =========================================================
# 2. Классические ML методы (на подвыборках для скорости)
# =========================================================
print("\nОбучение классических ML методов (на подвыборках)...")
np.random.seed(42)

def get_subset(X, y, n):
    idx = np.random.choice(len(X), min(n, len(X)), replace=False)
    return X[idx], y[idx]

# Бинарная
X_tr_bin, y_tr_bin = get_subset(x_train_bin_flat, y_train_bin, 5000)
X_te_bin, y_te_bin = get_subset(x_test_bin_flat, y_test_bin, 1000)

# Многоклассовая
X_tr_mc, y_tr_mc = get_subset(x_train_mc_flat, y_train_mc, 3000)
X_te_mc, y_te_mc = get_subset(x_test_mc_flat, y_test_mc, 600)

# Многометочная
X_tr_ml, y_tr_ml = get_subset(x_train_ml_flat, y_train_ml, 3000)
X_te_ml, y_te_ml = get_subset(x_test_ml_flat, y_test_ml, 600)

def run_classic_models(X_tr, y_tr, X_te, y_te, task_name):
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(kernel='linear', C=1.0),
        'DecisionTree': DecisionTreeClassifier(max_depth=10),
        'RandomForest': RandomForestClassifier(n_estimators=50, max_depth=10),
        'Bagging': BaggingClassifier(n_estimators=50, max_samples=0.5),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=3)
    }
    res = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr.ravel())
        y_pred = model.predict(X_te)
        acc = accuracy_score(y_te.ravel(), y_pred)
        print(f'{task_name} - {name}: {acc:.4f}')
        res[name] = (model, acc, y_pred)
    return res

res_bin = run_classic_models(X_tr_bin, y_tr_bin, X_te_bin, y_te_bin, 'Binary')
res_mc = run_classic_models(X_tr_mc, y_tr_mc, X_te_mc, y_te_mc, 'MultiClass')
res_ml = run_classic_models(X_tr_ml, y_tr_ml, X_te_ml, y_te_ml, 'MultiLabel')

# =========================================================
# 3. Свёрточные нейронные сети (CNN)
# =========================================================
print("\nОбучение CNN...")

def build_cnn_1(x_shape, n_classes, loss):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=x_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(n_classes, activation='softmax' if n_classes > 1 else 'sigmoid')
    ])
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    return model

def build_cnn_2(x_shape, n_classes, loss):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=x_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(n_classes, activation='softmax' if n_classes > 1 else 'sigmoid')
    ])
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    return model

def build_cnn_3(x_shape, n_classes, loss):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=x_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation='softmax' if n_classes > 1 else 'sigmoid')
    ])
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    return model

# Подвыборки для CNN (для скорости)
x_tr_bin_cnn, y_tr_bin_cnn = x_train_full_norm[:10000], y_train_bin[:10000]
x_te_bin_cnn, y_te_bin_cnn = x_test_full_norm[:2000], y_test_bin[:2000]

x_tr_mc_cnn, y_tr_mc_cnn = x_train_mc_norm[:5000], y_train_mc[:5000]
x_te_mc_cnn, y_te_mc_cnn = x_test_mc_norm[:1000], y_test_mc[:1000]

x_tr_ml_cnn, y_tr_ml_cnn = x_train_ml_norm[:3000], y_train_ml[:3000]
x_te_ml_cnn, y_te_ml_cnn = x_test_ml_norm[:600], y_test_ml[:600]

def train_and_eval_cnn(builder, x_tr, y_tr, x_te, y_te, n_classes, loss, title):
    model = builder(x_tr.shape[1:], n_classes, loss)
    hist = model.fit(x_tr, y_tr, epochs=5, batch_size=64, validation_split=0.2, verbose=0)
    loss_val, acc = model.evaluate(x_te, y_te, verbose=0)
    print(f'{title}: Accuracy = {acc:.4f}')
    # График
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist.history['accuracy'], label='train'); ax[0].plot(hist.history['val_accuracy'], label='val')
    ax[0].set_title(f'{title} - Accuracy'); ax[0].legend()
    ax[1].plot(hist.history['loss'], label='train'); ax[1].plot(hist.history['val_loss'], label='val')
    ax[1].set_title(f'{title} - Loss'); ax[1].legend()
    plt.tight_layout(); plt.savefig(f'{OUT}/cnn_{title.replace(" ", "_")}.png'); plt.close()
    return model, acc

# Бинарная
m1b, a1b = train_and_eval_cnn(build_cnn_1, x_tr_bin_cnn, y_tr_bin_cnn, x_te_bin_cnn, y_te_bin_cnn, 1, 'binary_crossentropy', 'CNN1 Binary')
m2b, a2b = train_and_eval_cnn(build_cnn_2, x_tr_bin_cnn, y_tr_bin_cnn, x_te_bin_cnn, y_te_bin_cnn, 1, 'binary_crossentropy', 'CNN2 Binary')
m3b, a3b = train_and_eval_cnn(build_cnn_3, x_tr_bin_cnn, y_tr_bin_cnn, x_te_bin_cnn, y_te_bin_cnn, 1, 'binary_crossentropy', 'CNN3 Binary')

# Многоклассовая
m1mc, a1mc = train_and_eval_cnn(build_cnn_1, x_tr_mc_cnn, y_tr_mc_cnn, x_te_mc_cnn, y_te_mc_cnn, 3, 'sparse_categorical_crossentropy', 'CNN1 MultiClass')
m2mc, a2mc = train_and_eval_cnn(build_cnn_2, x_tr_mc_cnn, y_tr_mc_cnn, x_te_mc_cnn, y_te_mc_cnn, 3, 'sparse_categorical_crossentropy', 'CNN2 MultiClass')
m3mc, a3mc = train_and_eval_cnn(build_cnn_3, x_tr_mc_cnn, y_tr_mc_cnn, x_te_mc_cnn, y_te_mc_cnn, 3, 'sparse_categorical_crossentropy', 'CNN3 MultiClass')

# Многометочная (реализована как многоклассовая с 3 классами для простоты)
m1ml, a1ml = train_and_eval_cnn(build_cnn_1, x_tr_ml_cnn, y_tr_ml_cnn, x_te_ml_cnn, y_te_ml_cnn, 3, 'sparse_categorical_crossentropy', 'CNN1 MultiLabel')
m2ml, a2ml = train_and_eval_cnn(build_cnn_2, x_tr_ml_cnn, y_tr_ml_cnn, x_te_ml_cnn, y_te_ml_cnn, 3, 'sparse_categorical_crossentropy', 'CNN2 MultiLabel')
m3ml, a3ml = train_and_eval_cnn(build_cnn_3, x_tr_ml_cnn, y_tr_ml_cnn, x_te_ml_cnn, y_te_ml_cnn, 3, 'sparse_categorical_crossentropy', 'CNN3 MultiLabel')

# =========================================================
# 4. Матрицы ошибок (для лучших моделей)
# =========================================================
print("\nПостроение матриц ошибок...")

def plot_cm(model, X, y, title, labels):
    y_pred = model.predict(X)
    if y_pred.ndim > 1: y_pred = np.argmax(y_pred, axis=1)
    cm = confusion_matrix(y.ravel(), y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title); plt.ylabel('Actual'); plt.xlabel('Prediction')
    plt.tight_layout(); plt.savefig(f'{OUT}/cm_{title.replace(" ", "_")}.png'); plt.close()

plot_cm(m3b, x_te_bin_cnn, y_te_bin_cnn, 'CNN3 Binary', ['Other', 'People'])
plot_cm(m3mc, x_te_mc_cnn, y_te_mc_cnn, 'CNN3 MultiClass', ['man', 'woman', 'baby'])
plot_cm(m3ml, x_te_ml_cnn, y_te_ml_cnn, 'CNN3 MultiLabel', ['lobster', 'crocodile', 'bus'])

print("\nГотово! Все результаты сохранены в папке results.")