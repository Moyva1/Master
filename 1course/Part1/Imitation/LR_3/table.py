import pandas as pd
import os

def main():
    if not os.path.exists('lab3_results.csv'):
        print("Ошибка: lab3_results.csv не найден. Запустите сначала task.py!")
        return

    df = pd.read_csv('lab3_results.csv')
    
    # Вычисляем средние и СКО
    summary = df.groupby('policy').agg({
        'coverage_pct': ['mean', 'std'],
        't80': ['mean', 'std'],
        't90': ['mean', 'std'],
        'recall': ['mean', 'std'],
        'precision': ['mean', 'std'],
        'false_alarms': ['mean', 'std'],
        'missed': ['mean'],
        'cost': ['mean', 'std']
    }).reset_index()

    names = {
        'central': 'Центральная', 
        'distributed': 'Распределенная (обмен)', 
        'no_exchange': 'Автономная (без обмена)'
    }
    
    html = """
    <html><head><meta charset="utf-8">
    <style>
        table { border-collapse: collapse; width: 100%; max-width: 1000px; font-family: Arial; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: center; font-size: 13px; }
        th { background-color: #f4f4f4; font-weight: bold; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        .left { text-align: left; }
    </style></head><body>
    <h2>Таблица 1 — Сравнение политик координации (Вариант 8, среднее ± СКО)</h2>
    <table>
        <tr>
            <th class="left">Политика</th>
            <th>Покрытие, %</th>
            <th>t80 (шаг)</th>
            <th>t90 (шаг)</th>
            <th>Recall</th>
            <th>Precision</th>
            <th>Ложные тревоги</th>
            <th>Пропущенные</th>
            <th>Затраты (у.е.)</th>
        </tr>"""

    # Безопасный перебор без iterrows
    for i in range(len(summary)):
        pol_key = summary['policy'].iloc[i]
        pol_ru = names.get(pol_key, pol_key)
        
        def fmt(metric, decimals=2):
            # Проверяем наличие СКО
            if (metric, 'std') in summary.columns:
                m = summary[(metric, 'mean')].iloc[i]
                s = summary[(metric, 'std')].iloc[i]
                if pd.isna(m): return "N/A"
                return f"{m:.{decimals}f} ± {s:.{decimals}f}"
            else:
                m = summary[(metric, 'mean')].iloc[i]
                if pd.isna(m): return "N/A"
                return f"{m:.{decimals}f}"
            
        html += f"""
        <tr>
            <td class="left"><b>{pol_ru}</b></td>
            <td>{fmt('coverage_pct', 1)}</td>
            <td>{fmt('t80', 1)}</td>
            <td>{fmt('t90', 1)}</td>
            <td>{fmt('recall', 3)}</td>
            <td>{fmt('precision', 3)}</td>
            <td>{fmt('false_alarms', 1)}</td>
            <td>{fmt('missed', 1)}</td>
            <td>{fmt('cost', 1)}</td>
        </tr>
        """
        
    html += """
    </table>
    <p><i>* t80, t90 — шаги достижения 80% и 90% покрытия. Затраты = число движений + 0.1 * отправленные сообщения.</i></p>
    </body></html>"""
    
    with open('lab3_table.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print("Готово! Таблица сохранена в 'lab3_table.html'. Откройте ее и скопируйте в Word.")

if __name__ == '__main__':
    main()