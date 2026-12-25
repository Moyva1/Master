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

quality = np.random.uniform(0.62, 0.99, N)

# Сдвинутый вверх убывающий компромисс:
# фронт от (0.62; ~100) к (0.99; ~58), близко к идеалу (1; 100)
performance = 172 - 115 * quality + np.random.normal(0, 3, N)
performance = np.clip(performance, 10, 100)

costs = np.column_stack([1 - quality, 1 - performance / 100.0])

print("=" * 60)
print("ИНФОРМАЦИЯ О ДАННЫХ")
print("=" * 60)
print(f"Общее количество решений    : {N}")
print(f"Диапазон качества Q         : {quality.min():.2f} - {quality.max():.2f}")
print(f"Диапазон производительности : {performance.min():.1f} - {performance.max():.1f}")
print(f"Среднее качество Q          : {quality.mean():.4f}")
print(f"Средняя производительность P: {performance.mean():.2f}")
print(f"Корреляция Q–P              : {np.corrcoef(quality, performance)[0, 1]:+.4f}")

# ============================================================
# 2. M1 — ПАРЕТО-ФРОНТ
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

order = np.argsort(quality[pareto_idx])
pareto_idx_sorted = pareto_idx[order]

print("\n1. МОДЕЛЬ 1: Поиск Парето-фронта")
print(f"Найдено Парето-решений: {len(pareto_idx)} из {N} ({len(pareto_idx)/N:.1%})")

# ============================================================
# 3. M2 — КВАЛИМЕТРИЯ ПО ИДЕАЛУ
# ============================================================
def metric_bests(pareto_set):
    ideal = pareto_set.min(axis=0)
    dists = {
        "euclidean": np.linalg.norm(pareto_set - ideal, axis=1),
        "manhattan": np.abs(pareto_set - ideal).sum(axis=1),
        "weighted": np.linalg.norm(
            (pareto_set - ideal) * np.array([2.0, 1.0]), axis=1
        ),
    }
    best = {name: int(np.argmin(dist)) for name, dist in dists.items()}
    return ideal, dists, best

ideal, dists, m2_best = metric_bests(pareto_points)
ideal_qp = (1.0 - ideal[0], 100.0 * (1.0 - ideal[1]))

print("\n2. МОДЕЛЬ 2: Квалиметрия по идеалу")
print(f"Идеальная точка (Q, P): ({ideal_qp[0]:.2f}; {ideal_qp[1]:.1f})")
for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    print(f"  {method:10s}: индекс {gi}, Q={quality[gi]:.2f}, P={performance[gi]:.1f}")

# ============================================================
# 4. M3 — МЕТОД УСТУПОК
# ============================================================
def concession(pareto_set, base_idx=0, concession_pct=20):
    base = pareto_set[:, base_idx]
    other = 1 - base_idx
    best = base.min()
    rng = base.max() - base.min()
    allowed = best + concession_pct / 100.0 * rng
    mask = base <= allowed + 1e-12
    filtered = pareto_set[mask]
    sol = filtered[int(np.argmin(filtered[:, other]))]
    local_idx = int(np.where(np.all(np.isclose(pareto_set, sol), axis=1))[0][0])
    return sol, local_idx, filtered, mask

def balanced_concession(pareto_set):
    score = 0.6 * pareto_set[:, 0] + 0.4 * pareto_set[:, 1]
    local_idx = int(np.argmin(score))
    return pareto_set[local_idx], local_idx

m3 = {}
_, li_q, _, _ = concession(pareto_points, base_idx=0, concession_pct=20)
m3["M3 (уступка по производительности)"] = li_q

_, li_p, _, _ = concession(pareto_points, base_idx=1, concession_pct=20)
m3["M3 (уступка по качеству)"] = li_p

_, li_bal = balanced_concession(pareto_points)
m3["M3 (сбалансированный)"] = li_bal

print("\n3. МОДЕЛЬ 3: Метод уступок")
for name, local_idx in m3.items():
    gi = pareto_idx[local_idx]
    print(f"  {name}: индекс {gi}, Q={quality[gi]:.2f}, P={performance[gi]:.1f}")

# ============================================================
# 5. M4 — КВАЛИМЕТРИЯ С «ВЕТО»
# ============================================================
def veto_check(global_idx, q_thr=0.75, p_thr=60.0, prod_thr=45.0):
    q, p = quality[global_idx], performance[global_idx]
    rules = {
        "Качество >= 0.75": q >= q_thr,
        "Производительность >= 60": p >= p_thr,
        "Q*P >= 45": q * p >= prod_thr,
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
    return rules, verdict, 100.0 * passed / total

rows = []
for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    _, verdict, score = veto_check(gi)
    rows.append({
        "Модель": f"M2 ({method})", "Индекс": gi,
        "Качество": round(quality[gi], 2),
        "Производительность": round(performance[gi], 1),
        "Вердикт M4": verdict, "Оценка, %": round(score, 0),
    })
for name, local_idx in m3.items():
    gi = pareto_idx[local_idx]
    _, verdict, score = veto_check(gi)
    rows.append({
        "Модель": name, "Индекс": gi,
        "Качество": round(quality[gi], 2),
        "Производительность": round(performance[gi], 1),
        "Вердикт M4": verdict, "Оценка, %": round(score, 0),
    })
summary = pd.DataFrame(rows)

print("\n4. МОДЕЛЬ 4: Квалиметрия с вето")
print(summary.to_string(index=False))

recommended = summary[summary["Вердикт M4"] == "ПРИНЯТО"]
print(f"\nПринято решений: {len(recommended)} из {len(summary)}")
if len(recommended) > 0:
    best = recommended.iloc[0]
    print(f"РЕКОМЕНДАЦИЯ: {best['Модель']} — Q={best['Качество']}, P={best['Производительность']}")

# ============================================================
# 6. ИССЛЕДОВАНИЕ 1: ВЛИЯНИЕ РАЗМЕРА ВЫБОРКИ
# ============================================================
def study_sample_size_impact(sizes=(20, 50, 100, 200)):
    results = []
    for size in sizes:
        q = np.random.uniform(0.62, 0.99, size)
        p = 172 - 115 * q + np.random.normal(0, 3, size)
        p = np.clip(p, 10, 100)
        c = np.column_stack([1 - q, 1 - p / 100.0])
        idx = is_pareto_efficient(c)
        pareto_size = int(np.sum(idx))
        results.append({
            "Размер выборки": size,
            "Размер Парето-фронта": pareto_size,
            "Доля Парето-решений": f"{pareto_size / size:.1%}",
        })
    return pd.DataFrame(results)

print("\n5.1. Влияние размера выборки:")
print(study_sample_size_impact().to_string(index=False))

# ============================================================
# 7. ИССЛЕДОВАНИЕ 2: ЧУВСТВИТЕЛЬНОСТЬ К ПОРОГУ КАЧЕСТВА
# ============================================================
def study_threshold_sensitivity():
    thresholds = np.arange(0.60, 0.91, 0.05)
    acceptance_rates = []
    for q_thr in thresholds:
        accepted = 0
        for gi in pareto_idx:
            _, verdict, _ = veto_check(gi, q_thr=q_thr)
            if verdict == "ПРИНЯТО":
                accepted += 1
        acceptance_rates.append(accepted / len(pareto_idx))
    return pd.DataFrame({
        "Порог качества": thresholds,
        "Доля принятых": acceptance_rates,
    })

print("\n5.2. Чувствительность к порогу качества:")
print(study_threshold_sensitivity().to_string(index=False))

# ============================================================
# ВСПОМОГАТЕЛЬНОЕ ДЛЯ ГРАФИКОВ (Q, P)
# ============================================================
def plot_veto_regions_qp(ax, xlim=(0.58, 1.05), ylim=(45, 105)):
    ax.axvspan(xlim[0], 0.75, alpha=0.10, color="red")
    ax.axhspan(ylim[0], 60.0, alpha=0.10, color="red")
    ax.axvline(0.75, linestyle="--", color="orange")
    ax.axhline(60.0, linestyle="--", color="orange")
    qs = np.linspace(xlim[0], xlim[1], 200)
    ps = 45.0 / qs
    m = (ps >= ylim[0]) & (ps <= ylim[1])
    ax.plot(qs[m], ps[m], linestyle=":", color="brown", linewidth=1)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

def pq_sorted():
    return quality[pareto_idx_sorted], performance[pareto_idx_sorted]

pq, pp = pq_sorted()

# ============================================================
# ГРАФИК 1 — M1: Парето-фронт
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(quality, performance, alpha=0.5, label="Все решения")
ax.scatter(quality[pareto_idx], performance[pareto_idx],
           color="red", s=55, label="Парето-фронт")
ax.plot(pq, pp, linestyle="--", color="red", alpha=0.7)
ax.scatter([1.0], [100.0], marker="*", s=280, color="gold",
           edgecolor="black", label="Идеальная точка (1; 100)")
plot_veto_regions_qp(ax)
ax.set_xlabel("Качество Q (больше — лучше)")
ax.set_ylabel("Производительность P (больше — лучше)")
ax.set_title("Модель 1: Парето-фронт")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# ГРАФИК 2 — M2: Квалиметрия по идеалу
# ============================================================
best_m2_global = pareto_idx[m2_best["weighted"]]

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(quality, performance, alpha=0.4, label="Все решения")
ax.scatter(quality[pareto_idx], performance[pareto_idx],
           color="red", s=40, label="Парето-фронт")
ax.plot(pq, pp, linestyle="--", color="red", alpha=0.6)
ax.scatter([1.0], [100.0], marker="*", s=280, color="gold",
           edgecolor="black", label="Идеальная точка (1; 100)")
ax.scatter([quality[best_m2_global]], [performance[best_m2_global]],
           color="green", s=140, label="Лучшее (Модель 2)")
plot_veto_regions_qp(ax)
ax.set_xlabel("Качество Q")
ax.set_ylabel("Производительность P")
ax.set_title("Модель 2: Квалиметрический анализ (близость к идеалу)")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# ГРАФИК 3 — Гибридный комплекс
# ============================================================
best_m3_global = pareto_idx[m3["M3 (сбалансированный)"]]

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(quality, performance, alpha=0.35, label="Все решения")
ax.scatter(quality[pareto_idx], performance[pareto_idx],
           color="red", s=35, label="Парето-фронт")
ax.plot(pq, pp, linestyle="--", color="red", alpha=0.6)
ax.scatter([quality[best_m2_global]], [performance[best_m2_global]],
           marker="s", s=150, color="green", label="Лучшее (Модель 2)")
ax.scatter([quality[best_m3_global]], [performance[best_m3_global]],
           marker="D", s=150, color="purple", label="Итог (Модель 3)")
ax.scatter([1.0], [100.0], marker="*", s=280, color="gold",
           edgecolor="black", label="Идеальная точка (1; 100)")
plot_veto_regions_qp(ax)
ax.set_xlabel("Качество Q")
ax.set_ylabel("Производительность P")
ax.set_title("ГИБРИДНЫЙ КОМПЛЕКС: Сводка всех моделей")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# ГРАФИК 4 — Модели 1–2
# ============================================================
colors_m2 = {"euclidean": "green", "manhattan": "blue", "weighted": "purple"}
markers_m2 = {"euclidean": "s", "manhattan": "^", "weighted": "P"}

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(quality, performance, alpha=0.35, label="Все решения")
ax.scatter(quality[pareto_idx], performance[pareto_idx],
           color="red", s=40, label="Парето-фронт")
ax.plot(pq, pp, linestyle="--", color="red", alpha=0.6)
for method, local_idx in m2_best.items():
    gi = pareto_idx[local_idx]
    ax.scatter(quality[gi], performance[gi],
               marker=markers_m2[method], s=130,
               color=colors_m2[method], edgecolor="black",
               label=f"M2 ({method})")
ax.scatter([1.0], [100.0], marker="*", s=280, color="gold",
           edgecolor="black", label="Идеальная точка (1; 100)")
plot_veto_regions_qp(ax)
ax.set_xlabel("Качество Q")
ax.set_ylabel("Производительность P")
ax.set_title("Модели 1–2: Парето-фронт и квалиметрия")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# ГРАФИК 5 — M3: Методы уступок
# ============================================================
m3_markers = ["D", "^", "v"]
m3_colors = ["orange", "darkorange", "goldenrod"]

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(quality, performance, alpha=0.35, label="Все решения")
ax.scatter(quality[pareto_idx], performance[pareto_idx],
           color="red", s=40, label="Парето-фронт")
ax.plot(pq, pp, linestyle="--", color="red", alpha=0.6)
for (name, local_idx), m, c in zip(m3.items(), m3_markers, m3_colors):
    gi = pareto_idx[local_idx]
    ax.scatter(quality[gi], performance[gi],
               marker=m, s=150, color=c, edgecolor="black", label=name)
ax.scatter([1.0], [100.0], marker="*", s=280, color="gold",
           edgecolor="black", label="Идеальная точка (1; 100)")
plot_veto_regions_qp(ax)
ax.set_xlabel("Качество Q")
ax.set_ylabel("Производительность P")
ax.set_title("Модель 3: Методы уступок")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# ГРАФИК 6 — M4: Результаты квалиметрии
# ============================================================
plot_df = summary.copy()
plot_df["key"] = plot_df["Индекс"].astype(str)
agg = plot_df.groupby("key").agg({
    "Качество": "first", "Производительность": "first",
    "Оценка, %": "first",
    "Модель": lambda s: ", ".join(s),
}).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(agg["Качество"], agg["Производительность"],
                c=agg["Оценка, %"], cmap="viridis",
                s=220, edgecolor="black", vmin=0, vmax=100)
plt.colorbar(sc, label="Оценка M4, %")

for _, row in agg.iterrows():
    ax.annotate(f"{row['Модель']} ({row['Оценка, %']:.0f}%)",
                (row["Качество"], row["Производительность"]),
                textcoords="offset points", xytext=(8, 8), fontsize=8)

ax.scatter([1.0], [100.0], marker="*", s=280, color="gold",
           edgecolor="black", label="Идеальная точка (1; 100)")
plot_veto_regions_qp(ax)
ax.set_xlabel("Качество Q")
ax.set_ylabel("Производительность P")
ax.set_title("Модель 4: Результаты квалиметрии (цвет — оценка в %)")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# ГРАФИК 7 — Сравнительный анализ решений
# ============================================================
x = np.arange(len(summary))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - width/2, summary["Качество"], width,
       label="Качество Q (больше лучше)")
ax.bar(x + width/2, summary["Производительность"] / 100.0,
       width, label="Производительность P/100 (больше лучше)")
ax.set_xticks(x)
ax.set_xticklabels(summary["Модель"], rotation=30, ha="right")
ax.set_ylabel("Нормированное значение")
ax.set_title("Сравнительный анализ решений")
ax.legend()
ax.grid(True, axis="y")
plt.tight_layout()
plt.show()