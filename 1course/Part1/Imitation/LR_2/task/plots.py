import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from scipy import stats

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

THRESHOLD = 0.85

def ci95(values):
    n = len(values)
    if n < 2: return (np.nan, np.nan)
    m = np.mean(values)
    s = np.std(values, ddof=1)
    h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return m - h, m + h

def main():
    df = pd.read_csv('lab2_results.csv')
    
    # Настройки для графиков: (Колонка в df, Заголовок, Подпись оси X)
    plots_config = [
        ('gaussian', 'Гауссовский шум', 'Стандартное отклонение (σ)'),
        ('missing', 'Случайные пропуски', 'Доля пропущенных пикселей'),
        ('mask', 'Локальная маска', 'Доля площади изображения'),
        ('quantization', 'Квантизация', 'Число уровней яркости')
    ]

    for noise_type, title, xlabel in plots_config:
        sub = df[df['noise_type'] == noise_type]
        
        # Группируем по уровню
        means = []
        lows = []
        highs = []
        levels = sorted(sub['level'].unique())
        
        for lvl in levels:
            vals = sub[sub['level'] == lvl]['accuracy'].values
            m = np.mean(vals)
            means.append(m)
            lo, hi = ci95(vals)
            # Если уровень детерминированный (1 значение), ДИ нет
            if np.isnan(lo) or len(vals) == 1:
                lows.append(m)
                highs.append(m)
            else:
                lows.append(lo)
                highs.append(hi)

        plt.figure()
        plt.plot(levels, means, marker='o', linewidth=2.5, label='Средняя точность', color='blue')
        
        # Заливка ДИ (только если есть разброс)
        if not all(np.isnan(lows)):
            plt.fill_between(levels, lows, highs, alpha=0.2, color='blue', label='95% ДИ')
        
        # Линия порога
        plt.axhline(y=THRESHOLD, color='red', linestyle='--', linewidth=2, label=f'Порог ({THRESHOLD*100}%)')
        
        # Красим точки ниже порога в красный
        for i, lvl in enumerate(levels):
            if means[i] < THRESHOLD:
                plt.scatter(lvl, means[i], color='red', zorder=5, s=60)

        plt.title(f'Устойчивость к возмущению: {title}')
        plt.xlabel(xlabel)
        plt.ylabel('Accuracy (Доля правильных ответов)')
        
        # Настройка оси X для квантизации (она убывает, инвертируем для логики)
        if noise_type == 'quantization':
            plt.gca().invert_xaxis() 
            
        plt.legend(loc='lower left')
        plt.tight_layout()
        plt.savefig(f'plot_lab2_{noise_type}.png', dpi=300)
        plt.close()

    print("Готово! 4 графика сохранены (plot_lab2_*.png).")

if __name__ == '__main__':
    main()