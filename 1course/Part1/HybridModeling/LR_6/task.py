# ============================================================
# Лабораторная работа № 6
# Вариант 8: K1 = Качество (max), K2 = Производительность (max)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================
# 1. ГЕНЕРАЦИЯ ДАННЫХ
# ============================================================
N = 60

quality = np.random.uniform(0.55, 0.99, N)

# Компромисс: чем выше качество, тем ниже производительность
performance = 150 - 110 * quality + np.random.normal(0, 8, N)
performance = np.clip(performance, 10, 100)

# Потери для минимизации:
# f1 = 1 - Q,  f2 = 1 - P/100
costs = np.column_stack([1 - quality, 1 - performance / 100.0])

# ============================================================
# 2. КРАТКАЯ СТАТИСТИКА ДАННЫХ
# ============================================================
print("=" * 60)
print("СТАТИСТИКА СГЕНЕРИРОВАННЫХ ДАННЫХ")
print("=" * 60)
print(f"Объём выборки               : {N}")
print(f"Среднее качество Q          : {quality.mean():.4f}")
print(f"Средняя производительность P: {performance.mean():.2f}")
print(f"Средние потери f1 = 1 - Q   : {costs[:, 0].mean():.4f}")
print(f"Средние потери f2 = 1 - P/100: {costs[:, 1].mean():.4f}")
print(f"Корреляция Q–P              : {np.corrcoef(quality, performance)[0, 1]:+.4f}")

# ============================================================
# 3. M1: ПОИСК ПАРЕТО-ФРОНТА (явная модель)
# ============================================================
def is_pareto_efficient(costs):
    n = len(costs)
    efficient = np.ones(n, dtype=bool)

    for i in range(n):
        if not efficient[i]:
            continue

        c1, c2 = costs[i]
        dominated = (
            (costs[:, 0] <= c1) &
            (costs[:, 1] <= c2) &
            ((costs[:, 0] < c1) | (costs[:, 1] < c2))
        )
        dominated[i] = False

        if np.any(dominated):
            efficient[i] = False

    return efficient

pareto_mask = is_pareto_efficient(costs)
pareto_idx = np.where(pareto_mask)[0]
pareto_points = costs[pareto_idx]

print("\n" + "=" * 60)
print("1. МОДЕЛЬ 1: Поиск Парето-фронта")
print("=" * 60)
print(f"Найдено Парето-решений: {len(pareto_idx)} из {N} ({len(pareto_idx) / N:.1%})")
print("Индексы:", list(pareto_idx))

# ============================================================
# 4. M2: КВАЛИМЕТРИЯ ПО ИДЕАЛЬНОЙ ТОЧКЕ (неявная модель)
# ============================================================
def metric_bests(pareto_set):
    # Для варианта 8 идеальная точка в потерях: (0; 0)
    ideal = np.array([0.0, 0.0])

    dists = {
        "euclidean": np.linalg.norm(pareto_set - ideal, axis=1),
        "manhattan": np.abs(pareto_set - ideal).sum(axis=1),
        "weighted": np.linalg.norm(
            (pareto_set - ideal) * np.array([2.0, 1.0]), axis=1
        )
    }

    best = {name: int(np.argmin(dist)) for name, dist in dists.items()}
    return ideal, dists, best

ideal, dists, m2_best = metric_bests(pareto_points)

print("\n" + "=" * 60)
print("2. МОДЕЛЬ 2: Квалиметрический анализ Парето-фронта")
print("=" * 60)
print("Идеальная точка: Q=1.0, P=100.0")
for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    print(f"  {method:10s}: индекс {gi}, Q={quality[gi]:.2f}, P={performance[gi]:.1f}")

# ============================================================
# 5. M3: МЕТОД УСТУПОК (явная модель)
# ============================================================
def concession(pareto_set, base_idx=0, concession_pct=20):
    """
    base_idx = 0: базовый критерий — качество (f1)
    base_idx = 1: базовый критерий — производительность (f2)
    """
    base = pareto_set[:, base_idx]
    other = 1 - base_idx

    best = base.min()
    rng = base.max() - base.min()
    allowed = best + concession_pct / 100.0 * rng

    mask = base <= allowed + 1e-12
    filtered = pareto_set[mask]

    best_in_filtered = int(np.argmin(filtered[:, other]))
    sol = filtered[best_in_filtered]

    local_idx = int(np.where(np.all(np.isclose(pareto_set, sol), axis=1))[0][0])
    return sol, local_idx, filtered, mask

def balanced_concession(pareto_set):
    # Сбалансированное решение по нормированным потерям
    f1 = pareto_set[:, 0]
    f2 = pareto_set[:, 1]
    f1n = (f1 - f1.min()) / (f1.max() - f1.min() + 1e-12)
    f2n = (f2 - f2.min()) / (f2.max() - f2.min() + 1e-12)
    score = 0.5 * f1n + 0.5 * f2n
    local_idx = int(np.argmin(score))
    return pareto_set[local_idx], local_idx

m3 = {}

_, li_q, _, _ = concession(pareto_points, base_idx=0, concession_pct=20)
m3["M3 (уступка по качеству)"] = li_q

_, li_p, _, _ = concession(pareto_points, base_idx=1, concession_pct=20)
m3["M3 (уступка по производительности)"] = li_p

_, li_bal = balanced_concession(pareto_points)
m3["M3 (сбалансированный)"] = li_bal

print("\n" + "=" * 60)
print("3. МОДЕЛЬ 3: Метод уступок")
print("=" * 60)
for name, local_idx in m3.items():
    gi = pareto_idx[local_idx]
    print(f"  {name}: индекс {gi}, Q={quality[gi]:.2f}, P={performance[gi]:.1f}")

# ============================================================
# 6. M4: КВАЛИМЕТРИЯ С «ВЕТО» (неявная модель)
# ============================================================
def veto_check(global_idx, q_thr=0.75, p_thr=60.0, prod_thr=45.0):
    q = quality[global_idx]
    p = performance[global_idx]

    rules = {
        "Качество >= 0.75": q >= q_thr,
        "Производительность >= 60": p >= p_thr,
        "Q*P >= 45": q * p >= prod_thr
    }

    passed = sum(rules.values())
    total = len(rules)

    if not rules["Качество >= 0.75"]:
        verdict = "ОТКЛОНЕНО (вето по качеству)"
    elif not rules["Производительность >= 60"]:
        verdict = "ОТКЛОНЕНО (вето по производительности)"
    elif all(rules.values()):
        verdict = "ПРИНЯТО"
    else:
        verdict = "УСЛОВНО ПРИНЯТО"

    score = 100.0 * passed / total
    return rules, verdict, score

candidate_rows = []

for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    rules, verdict, score = veto_check(gi)
    candidate_rows.append({
        "Модель": f"M2 ({method})",
        "Индекс": gi,
        "Качество": round(quality[gi], 2),
        "Производительность": round(performance[gi], 1),
        "f1": round(costs[gi, 0], 3),
        "f2": round(costs[gi, 1], 3),
        "Метод": "Квалиметрия",
        "Вердикт M4": verdict,
        "Оценка, %": round(score, 0)
    })

for name, local_idx in m3.items():
    gi = pareto_idx[local_idx]
    rules, verdict, score = veto_check(gi)
    candidate_rows.append({
        "Модель": name,
        "Индекс": gi,
        "Качество": round(quality[gi], 2),
        "Производительность": round(performance[gi], 1),
        "f1": round(costs[gi, 0], 3),
        "f2": round(costs[gi, 1], 3),
        "Метод": "Уступки",
        "Вердикт M4": verdict,
        "Оценка, %": round(score, 0)
    })

candidates = pd.DataFrame(candidate_rows)

print("\n" + "=" * 60)
print("4. МОДЕЛЬ 4: Расширенный квалиметрический анализ")
print("=" * 60)
print(candidates.to_string(index=False))

# Выбираем лучший метод M2 по оценке M4
m2_scores = {}
for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    _, _, score = veto_check(gi)
    m2_scores[method] = score

best_m2_method = max(m2_scores, key=m2_scores.get)
best_m2_local = m2_best[best_m2_method]
best_m2_global = pareto_idx[best_m2_local]

print(f"\nЛучший метод M2 по M4: {best_m2_method} ({m2_scores[best_m2_method]:.0f}%)")

# Итоговая рекомендация
best_row = candidates.sort_values(
    ["Оценка, %", "Качество"], ascending=[False, False]
).iloc[0]

print(f"\nРЕКОМЕНДАЦИЯ: {best_row['Модель']} — "
      f"Q={best_row['Качество']}, P={best_row['Производительность']}, "
      f"оценка {best_row['Оценка, %']:.0f}%")

# ============================================================
# ГРАФИК 1. Модель 1: Парето-фронт
# ============================================================
plt.figure(figsize=(9, 6))
plt.scatter(costs[:, 0], costs[:, 1], alpha=0.7, label="Все решения")
plt.scatter(pareto_points[:, 0], pareto_points[:, 1],
            color="red", s=60, label="Парето-фронт")
plt.xlabel("1 - Качество (f1) -> Меньше лучше")
plt.ylabel("1 - Производительность/100 (f2) -> Меньше лучше")
plt.title("Модель 1: Многокритериальная оптимизация (Парето-фронт)")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# ГРАФИК 2. Модель 2: квалиметрия по идеальной точке
# ============================================================
plt.figure(figsize=(9, 6))
plt.scatter(costs[:, 0], costs[:, 1], alpha=0.5, label="Все решения")
plt.scatter(pareto_points[:, 0], pareto_points[:, 1],
            color="red", s=45, label="Парето-фронт")
plt.scatter([ideal[0]], [ideal[1]], marker="*", s=250,
            color="gold", edgecolor="black", label="Идеальная точка")
plt.scatter([costs[best_m2_global, 0]], [costs[best_m2_global, 1]],
            color="green", s=120,
            label=f"Лучшее (Модель 2, {best_m2_method})")

plt.xlabel("1 - Качество (f1)")
plt.ylabel("1 - Производительность/100 (f2)")
plt.title("Модель 2: Квалиметрический анализ (близость к идеалу)")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# ГРАФИК 3. Гибридный комплекс: сводка всех моделей
# ============================================================
best_m3_local = m3["M3 (сбалансированный)"]
best_m3_global = pareto_idx[best_m3_local]

plt.figure(figsize=(9, 6))
plt.scatter(costs[:, 0], costs[:, 1], alpha=0.35, label="Все решения")
plt.scatter(pareto_points[:, 0], pareto_points[:, 1],
            color="red", s=40, label="Парето-фронт")

plt.scatter([costs[best_m2_global, 0]], [costs[best_m2_global, 1]],
            marker="s", s=150, color="green",
            label=f"Лучшее (Модель 2, {best_m2_method})")

plt.scatter([costs[best_m3_global, 0]], [costs[best_m3_global, 1]],
            marker="D", s=150, color="purple",
            label="Итог (Модель 3, сбалансированный)")

# Вето по качеству: Q < 0.75 => f1 > 0.25
plt.axvspan(0.25, costs[:, 0].max() + 0.05, alpha=0.10, color="red",
            label="Зона вето (низкое качество)")
plt.axvline(0.25, linestyle="--", color="orange",
            label="Порог качества (Q=0.75)")

plt.xlabel("1 - Качество (f1)")
plt.ylabel("1 - Производительность/100 (f2)")
plt.title("ГИБРИДНЫЙ КОМПЛЕКС: Сводка всех моделей")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# ГРАФИК 4. Модели 1-2: Парето-фронт и квалиметрия
# ============================================================
plt.figure(figsize=(9, 6))
plt.scatter(costs[:, 0], costs[:, 1], alpha=0.35, label="Все решения")
plt.scatter(pareto_points[:, 0], pareto_points[:, 1],
            color="red", s=45, label="Парето-фронт")

colors_m2 = {"euclidean": "green", "manhattan": "blue", "weighted": "purple"}
for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    plt.scatter(costs[gi, 0], costs[gi, 1], marker="s", s=110,
                color=colors_m2[method], label=f"M2 ({method})")

plt.xlabel("1 - Качество (f1)")
plt.ylabel("1 - Производительность/100 (f2)")
plt.title("Модели 1-2: Парето-фронт и квалиметрия")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# ГРАФИК 5. Модель 3: методы уступок
# ============================================================
plt.figure(figsize=(9, 6))
plt.scatter(costs[:, 0], costs[:, 1], alpha=0.35, label="Все решения")
plt.scatter(pareto_points[:, 0], pareto_points[:, 1],
            color="red", s=45, label="Парето-фронт")

m3_markers = ["D", "^", "v"]
m3_colors = ["orange", "darkorange", "goldenrod"]
for (name, local_idx), marker, color in zip(m3.items(), m3_markers, m3_colors):
    gi = pareto_idx[local_idx]
    plt.scatter(costs[gi, 0], costs[gi, 1], marker=marker, s=150,
                color=color, edgecolor="black", label=name)

plt.xlabel("1 - Качество (f1)")
plt.ylabel("1 - Производительность/100 (f2)")
plt.title("Модель 3: Методы уступок")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# ГРАФИК 6. Модель 4: результаты квалиметрии (цвет = оценка %)
# ============================================================
# Объединяем кандидатов с одинаковыми координатами, чтобы не было наложений
plot_df = candidates.copy()
plot_df["key"] = plot_df["f1"].astype(str) + "_" + plot_df["f2"].astype(str)

agg = plot_df.groupby("key").agg({
    "f1": "first",
    "f2": "first",
    "Оценка, %": "first",
    "Модель": lambda s: ", ".join(s)
}).reset_index(drop=True)

plt.figure(figsize=(10, 7))
sc = plt.scatter(agg["f1"], agg["f2"], c=agg["Оценка, %"],
                 cmap="viridis", s=180, edgecolor="black")
plt.colorbar(sc, label="Оценка M4, %")

for _, row in agg.iterrows():
    plt.annotate(
        f"{row['Модель']} ({row['Оценка, %']:.0f}%)",
        (row["f1"], row["f2"]),
        textcoords="offset points",
        xytext=(6, 6),
        fontsize=8
    )

plt.xlabel("1 - Качество (f1)")
plt.ylabel("1 - Производительность/100 (f2)")
plt.title("Модель 4: Результаты квалиметрии (цвет - оценка в %)")
plt.grid(True)
plt.show()

# ============================================================
# ГРАФИК 7. Сравнительный анализ решений
# ============================================================
x = np.arange(len(candidates))
width = 0.35

plt.figure(figsize=(12, 5))
plt.bar(x - width/2, candidates["Качество"], width,
        label="Качество Q (больше лучше)")
plt.bar(x + width/2, candidates["Производительность"] / 100.0,
        width, label="Производительность P/100 (больше лучше)")

plt.xticks(x, candidates["Модель"], rotation=30, ha="right")
plt.ylabel("Нормированное значение")
plt.title("Сравнительный анализ решений")
plt.legend()
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()
# ============================================================
# 5.1. Исследование 1: Влияние размера выборки
# ============================================================
def study_sample_size_impact(sizes=(20, 50, 100, 200)):
    results = []
    np.random.seed(42)  # для воспроизводимости

    for size in sizes:
        q = np.random.uniform(0.55, 0.99, size)
        p = np.clip(150 - 110 * q + np.random.normal(0, 8, size), 10, 100)
        c = np.column_stack([1 - q, 1 - p / 100.0])

        idx = is_pareto_efficient(c)
        pareto_size = int(np.sum(idx))

        results.append({
            "Размер выборки": size,
            "Размер Парето-фронта": pareto_size,
            "Доля Парето-решений": f"{pareto_size / size:.1%}"
        })

    return pd.DataFrame(results)

print("\n" + "=" * 60)
print("5.1. ВЛИЯНИЕ РАЗМЕРА ВЫБОРКИ НА ПАРЕТО-ФРОНТ")
print("=" * 60)
sample_df = study_sample_size_impact()
print(sample_df.to_string(index=False))

# График к исследованию 1
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(sample_df["Размер выборки"],
             sample_df["Размер Парето-фронта"], "o-", linewidth=2)
axes[0].set_xlabel("Размер выборки N")
axes[0].set_ylabel("Количество Парето-решений")
axes[0].set_title("Абсолютный размер Парето-фронта")
axes[0].grid(True)

ratios = [float(x.strip("%")) for x in sample_df["Доля Парето-решений"]]
axes[1].plot(sample_df["Размер выборки"], ratios, "s-",
             linewidth=2, color="orange")
axes[1].set_xlabel("Размер выборки N")
axes[1].set_ylabel("Доля Парето-решений, %")
axes[1].set_title("Доля Парето-решений")
axes[1].grid(True)

plt.tight_layout()
plt.show()

# ============================================================
# 5.2. Исследование 2: Чувствительность к порогу качества
# ============================================================
def study_threshold_sensitivity(thresholds=np.arange(0.60, 0.91, 0.05)):
    acceptance_rates = []

    for q_thr in thresholds:
        accepted = 0
        for gi in pareto_idx:
            _, verdict, _ = veto_check(gi, q_thr=q_thr)
            if verdict == "ПРИНЯТО":
                accepted += 1
        acceptance_rates.append(accepted / len(pareto_idx))

    df = pd.DataFrame({
        "Порог качества": np.round(thresholds, 2),
        "Доля принятых": [f"{r:.1%}" for r in acceptance_rates]
    })

    plt.figure(figsize=(9, 5))
    plt.plot(thresholds, acceptance_rates, "s-", linewidth=2)
    plt.xlabel("Порог качества Qmin")
    plt.ylabel("Доля принятых Парето-решений")
    plt.title("Чувствительность квалиметрического анализа к порогу качества")
    plt.grid(True)
    plt.show()

    return df

print("\n" + "=" * 60)
print("5.2. ЧУВСТВИТЕЛЬНОСТЬ К ПОРОГУ КАЧЕСТВА")
print("=" * 60)
sens_df = study_threshold_sensitivity()
print(sens_df.to_string(index=False))