import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import time

# ==========================================
# Параметры варианта 8
# ==========================================
SPLIT_SEED_1 = 77
SPLIT_SEED_2 = 177
PERTURB_SEEDS = list(range(17000, 17050)) # 50 seed

SIGMAS = [0, 1.2, 2.2, 4.5, 7.5]
MISSING_RATIOS = [0, 0.06, 0.16, 0.26, 0.40]
QUANT_LEVELS = [16, 12, 9, 4, 2]

THRESHOLD = 0.85 # Минимально допустимая точность (Accuracy)

def main():
    print("Загрузка данных...")
    digits = load_digits()
    X, y = digits.data, digits.target

    # 1. Разбиение (1258 / 269 / 270)
    # Сначала отделяем тест (270)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=270, stratify=y, random_state=SPLIT_SEED_1
    )
    # Затем отделяем валидацию (269) от трейна (1258)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=269, stratify=y_trainval, random_state=SPLIT_SEED_2
    )
    print(f"Размеры: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    # 2. Обучение модели
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit(X_train_scaled, y_train)
    
    # Медианы для заполнения пропусков (строго по обучающей выборке!)
    medians = np.median(X_train, axis=0)

    # Базовый результат без шума
    X_test_scaled = scaler.transform(X_test)
    base_pred = clf.predict(X_test_scaled)
    print(f"\nБазовая точность (без шума): {accuracy_score(y_test, base_pred):.4f}")

    results = []

    def evaluate_perturbation(noise_type, level, X_perturbed, seed=None):
        """Применяет масштабировщик, предсказывает и сохраняет метрики."""
        X_scaled = scaler.transform(X_perturbed)
        pred = clf.predict(X_scaled)
        
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average='macro')
        bal_acc = balanced_accuracy_score(y_test, pred)
        
        results.append({
            'noise_type': noise_type,
            'level': level,
            'seed': seed,
            'accuracy': acc,
            'macro_f1': f1,
            'balanced_accuracy': bal_acc
        })

    # --- 3. Гауссовский шум ---
    print("Генерация гауссовского шума...")
    for sigma in SIGMAS:
        if sigma == 0:
            evaluate_perturbation('gaussian', sigma, X_test, seed=None)
        else:
            for seed in PERTURB_SEEDS:
                rng = np.random.default_rng(seed)
                noise = rng.normal(0, sigma, X_test.shape)
                X_noisy = np.clip(X_test + noise, 0, 16) # Ограничение 0-16
                evaluate_perturbation('gaussian', sigma, X_noisy, seed)

    # --- 4. Пропуски (Missing Pixels) ---
    print("Генерация пропусков...")
    for ratio in MISSING_RATIOS:
        if ratio == 0:
            evaluate_perturbation('missing', ratio, X_test, seed=None)
        else:
            for seed in PERTURB_SEEDS:
                rng = np.random.default_rng(seed)
                mask = rng.random(X_test.shape) < ratio
                X_missing = X_test.copy()
                # Заменяем на медианы (где True в маске)
                X_missing[mask] = np.take(medians, np.where(mask)[1])
                evaluate_perturbation('missing', ratio, X_missing, seed)

    # --- 5. Локальная маска (Local Mask) ---
    print("Генерация локальных масок...")
    for ratio in MISSING_RATIOS:
        if ratio == 0:
            evaluate_perturbation('mask', ratio, X_test, seed=None)
        else:
            area = int(ratio * 64)
            for seed in PERTURB_SEEDS:
                rng = np.random.default_rng(seed)
                X_mask = X_test.copy()
                
                for i in range(len(X_mask)):
                    # Ищем прямоугольник с площадью примерно area
                    while True:
                        h = rng.integers(1, 9)
                        w = rng.integers(1, 9)
                        if h * w >= area:
                            break
                    
                    # Случайная позиция
                    y0 = rng.integers(0, 8 - h + 1)
                    x0 = rng.integers(0, 8 - w + 1)
                    
                    img = X_mask[i].reshape(8, 8)
                    img[y0:y0+h, x0:x0+w] = 0 # Зануляем
                    X_mask[i] = img.flatten()
                    
                evaluate_perturbation('mask', ratio, X_mask, seed)

    # --- 6. Квантизация (Детерминированная) ---
    print("Квантизация...")
    for levels in QUANT_LEVELS:
        if levels == 16:
            evaluate_perturbation('quantization', levels, X_test, seed=None)
        else:
            # Формула: округляем до ближайшего шага
            # 16 уровней (0..15) делят шкалу 0..16 на 15 отрезков
            step = 16.0 / (levels - 1)
            X_quant = np.round(X_test / step) * step
            evaluate_perturbation('quantization', levels, X_quant, seed=None)

    # --- Сохранение результатов ---
    df = pd.DataFrame(results)
    df.to_csv('lab2_results.csv', index=False)
    print(f"\nГотово! Сохранено {len(df)} строк в lab2_results.csv")
    
    # Вывод сводки по базовым уровням
    print("\nПроверка базовых уровней:")
    print(df[df['level'] == 0].head(1)[['noise_type', 'accuracy']])

if __name__ == '__main__':
    start = time.time()
    main()
    print(f"Время выполнения: {time.time() - start:.1f} сек.")