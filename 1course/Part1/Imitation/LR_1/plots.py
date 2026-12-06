import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from scipy import stats
from task import run_single, LAMBDA, MU_EQUAL, MU_EXTRA, SEEDS, F1, F2

# Настройка стиля графиков
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

def ci95(values):
    values = [v for v in values if not math.isnan(v)]
    n = len(values)
    if n < 2: return np.nan, np.nan
    m = np.mean(values)
    s = np.std(values, ddof=1)
    h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return m - h, m + h

def main():
    print("Чтение runs.csv...")
    try:
        df = pd.read_csv('runs.csv')
    except FileNotFoundError:
        print("Ошибка: файл runs.csv не найден. Сначала запустите task.py!")
        return

    # =========================================================
    # ГРАФИК 1: Зависимость p95 от интенсивности λ
    # =========================================================
    print("Построение графика 1: p95 от λ (нужно время для доп. прогонов)...")
    lambdas = [0.45, 0.60, 0.75]
    scenarios = [('central', None, 'Центр'), 
                 ('separate', MU_EQUAL, 'Отдельные очереди'), 
                 ('common', MU_EQUAL, 'Общая очередь')]
    
    plot1_data = []
    for lam in lambdas:
        for arch, mu_p, label in scenarios:
            # Для новых лямбд запускаем быстрые прогоны (по 10 seed для скорости)
            if lam != LAMBDA:
                w_p95_vals = []
                for seed in SEEDS[:10]: 
                    # Временная подмена глобальной LAMBDA для теста
                    import task
                    old_lambda = task.LAMBDA
                    task.LAMBDA = lam
                    m = task.run_single(arch, mu_p, 0.0, seed)
                    task.LAMBDA = old_lambda
                    w_p95_vals.append(m['W_p95'])
                plot1_data.append({'lambda': lam, 'arch': label, 'W_p95': np.mean(w_p95_vals)})
            else:
                # Берем из основного runs.csv
                if arch == 'central': name = 'C_base'
                elif arch == 'separate': name = 'P_sep_eq'
                else: name = 'P_com_eq'
                sub = df[df['scenario'] == name]
                plot1_data.append({'lambda': lam, 'arch': label, 'W_p95': sub['W_p95'].mean()})

    df_p1 = pd.DataFrame(plot1_data)
    plt.figure()
    sns.lineplot(data=df_p1, x='lambda', y='W_p95', hue='arch', marker='o', linewidth=2.5, markersize=8)
    plt.title('Зависимость p95 задержки от интенсивности поступлений (λ)')
    plt.xlabel('Интенсивность поступлений (λ)')
    plt.ylabel('p95 задержки (W)')
    plt.axvline(x=0.60, color='gray', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('plot1_p95_vs_lambda.png', dpi=300)
    plt.close()

    # =========================================================
    # ГРАФИК 2: Потери при разных долях отказов (f)
    # =========================================================
    print("Построение графика 2: Потери от f...")
    f_data = []
    configs = [
        ('C_base', 'Центр', 0.0), ('C_f12', 'Центр', 0.12), ('C_f18', 'Центр', 0.18),
        ('P_sep_eq', 'Отдельные', 0.0), ('P_sep_f12', 'Отдельные', 0.12), ('P_sep_f18', 'Отдельные', 0.18),
        ('P_com_eq', 'Общая', 0.0), ('P_com_f12', 'Общая', 0.12), ('P_com_f18', 'Общая', 0.18)
    ]
    for name, arch_label, f_val in configs:
        if name in df['scenario'].values:
            sub = df[df['scenario'] == name]
            f_data.append({'f': f_val, 'arch': arch_label, 'lost_rate': sub['lost_rate'].mean()})

    df_p2 = pd.DataFrame(f_data)
    plt.figure()
    sns.barplot(data=df_p2, x='f', y='lost_rate', hue='arch')
    plt.title('Доля потерянных запросов при разной вероятности отказов (f)')
    plt.xlabel('Стационарная доля недоступности (f)')
    plt.ylabel('Доля потерянных запросов')
    plt.tight_layout()
    plt.savefig('plot2_losses_vs_f.png', dpi=300)
    plt.close()

    # =========================================================
    # ГРАФИК 3: Распределение задержек (Boxplot по прогонам)
    # =========================================================
    print("Построение графика 3: Распределение p95...")
    # Сравниваем базовые сценарии без отказов
    base_scenarios = ['C_base', 'P_sep_eq', 'P_com_eq']
    df_p3 = df[df['scenario'].isin(base_scenarios)].copy()
    df_p3['scenario'] = df_p3['scenario'].map({'C_base': 'Центр', 'P_sep_eq': 'Отдельные', 'P_com_eq': 'Общая'})
    
    plt.figure()
    sns.boxplot(data=df_p3, x='scenario', y='W_p95', palette='Set2')
    sns.stripplot(data=df_p3, x='scenario', y='W_p95', color='black', alpha=0.3, jitter=True)
    plt.title('Разброс p95 задержки по 30 прогонам (без отказов)')
    plt.xlabel('Архитектура')
    plt.ylabel('p95 задержки (W)')
    plt.tight_layout()
    plt.savefig('plot3_distribution.png', dpi=300)
    plt.close()

    # =========================================================
    # ГРАФИК 4: Использование и Доступность
    # =========================================================
    print("Построение графика 4: Использование vs Доступность...")
    df_p4 = []
    for name in base_scenarios:
        sub = df[df['scenario'] == name]
        df_p4.append({
            'Архитектура': name,
            'Использование': sub['utilization'].mean(),
            'Доступность': sub['availability'].mean()
        })
    df_p4 = pd.DataFrame(df_p4)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df_p4))
    width = 0.35
    
    ax1.bar(x - width/2, df_p4['Использование'], width, label='Использование мощности', color='skyblue')
    ax1.set_ylabel('Доля использования', color='skyblue')
    ax1.tick_params(axis='y', labelcolor='skyblue')
    ax1.set_ylim(0, 1.1)
    
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, df_p4['Доступность'], width, label='Доступность (1 - потери)', color='salmon')
    ax2.set_ylabel('Доступность', color='salmon')
    ax2.tick_params(axis='y', labelcolor='salmon')
    ax2.set_ylim(0.8, 1.01)
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_p4['Архитектура'])
    plt.title('Компромисс: Использование мощности и Доступность (f=0)')
    fig.tight_layout()
    plt.savefig('plot4_util_vs_avail.png', dpi=300)
    plt.close()

    print("Готово! Все 4 графика сохранены в папку с вашим проектом.")

if __name__ == '__main__':
    main()