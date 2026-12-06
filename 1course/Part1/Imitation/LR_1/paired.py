import pandas as pd
import os

# Перевод названий метрик
metric_map = {
    'W_mean': 'W (среднее)',
    'W_p95': 'W (p95)',
    'L': 'L (в системе)',
    'Lq': 'Lq (в очереди)',
    'lost_rate': 'Доля потерь',
    'utilization': 'Использование'
}

# Перевод сценариев
name_map = {
    'C_base': 'Центр (база)', 'P_sep_eq': 'Отдельные', 'P_com_eq': 'Общая',
    'P_sep_extra': 'Отд. (доп)', 'P_com_extra': 'Общ. (доп)',
    'C_f12': 'Центр (f=0.12)', 'C_f18': 'Центр (f=0.18)',
    'P_sep_f12': 'Отд. (f=0.12)', 'P_sep_f18': 'Отд. (f=0.18)',
    'P_com_f12': 'Общ. (f=0.12)', 'P_com_f18': 'Общ. (f=0.18)'
}

def main():
    if not os.path.exists('paired_diffs.csv'):
        print("Ошибка: paired_diffs.csv не найден.")
        return

    df = pd.read_csv('paired_diffs.csv')
    
    html_content = """
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            table { border-collapse: collapse; width: 100%; max-width: 900px; box-shadow: 0 1px 3px rgba(0,0,0,0.2); }
            th, td { border: 1px solid #dddddd; padding: 8px 12px; text-align: center; font-size: 14px; }
            th { background-color: #f4f4f4; font-weight: bold; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            .sig { background-color: #e8f5e9; font-weight: bold; } /* Зеленый для значимых */
            .not-sig { color: #888; } /* Серый для незначимых */
            .left { text-align: left; }
        </style>
    </head>
    <body>
        <h2>Таблица 3 — Парные разности метрик (Сценарий А минус Сценарий Б)</h2>
        <table>
            <tr>
                <th class="left">Сравнение (А − Б)</th>
                <th>Метрика</th>
                <th>Средняя разность</th>
                <th>95% ДИ</th>
                <th>Значимо?</th>
            </tr>
    """

    for _, row in df.iterrows():
        a = name_map.get(row['A'], row['A'])
        b = name_map.get(row['B'], row['B'])
        met = metric_map.get(row['metric'], row['metric'])
        
        diff = row['mean_diff']
        lo = row['ci_lo']
        hi = row['ci_hi']
        
        # Определяем значимость по ДИ
        is_sig = (lo > 0 and hi > 0) or (lo < 0 and hi < 0)
        row_class = 'class="sig"' if is_sig else 'class="not-sig"'
        sig_text = "Да" if is_sig else "Нет"
        
        # Форматируем числа со знаком
        diff_str = f"{diff:+.4f}"
        ci_str = f"[{lo:+.4f}, {hi:+.4f}]"

        html_content += f"""
            <tr {row_class}>
                <td class="left">{a} − {b}</td>
                <td>{met}</td>
                <td>{diff_str}</td>
                <td>{ci_str}</td>
                <td>{sig_text}</td>
            </tr>
        """

    html_content += """
        </table>
        <p><i>* Зеленым выделены статистически значимые различия (95% доверительный интервал не содержит ноль). 
        Серым — различия в пределах статистического шума.</i></p>
    </body>
    </html>
    """
    
    with open('paired_table.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    print("Готово! Откройте 'paired_table.html' и скопируйте в Word.")

if __name__ == '__main__':
    main()