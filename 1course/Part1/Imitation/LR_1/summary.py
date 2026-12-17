import pandas as pd
import os
import numpy as np

# Словарь для перевода названий сценариев на русский
name_map = {
    'C_base': 'Центр (база)',
    'P_sep_eq': 'Отдельные (равные)',
    'P_com_eq': 'Общая (равные)',
    'P_sep_extra': 'Отдельные (доп. мощн.)',
    'P_com_extra': 'Общая (доп. мощн.)',
    'C_f12': 'Центр (f=0.12)',
    'C_f18': 'Центр (f=0.18)',
    'P_sep_f12': 'Отдельные (f=0.12)',
    'P_sep_f18': 'Отдельные (f=0.18)',
    'P_com_f12': 'Общая (f=0.12)',
    'P_com_f18': 'Общая (f=0.18)'
}

def format_ci(mean, lo, hi, decimals=3):
    if pd.isna(mean): return "N/A"
    if pd.isna(lo) or pd.isna(hi) or lo == hi:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"

def main():
    if not os.path.exists('summary.csv'):
        print("Ошибка: summary.csv не найден.")
        return

    df = pd.read_csv('summary.csv')
    
    html_content = """
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            table { border-collapse: collapse; width: 100%; max-width: 1100px; box-shadow: 0 1px 3px rgba(0,0,0,0.2); }
            th, td { border: 1px solid #dddddd; padding: 8px 10px; text-align: center; font-size: 14px; }
            th { background-color: #f4f4f4; font-weight: bold; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            .left { text-align: left; }
        </style>
    </head>
    <body>
        <h2>Таблица 2 — Сводные результаты симуляции (среднее [95% ДИ])</h2>
        <table>
            <tr>
                <th class="left">Сценарий</th>
                <th>W (среднее)</th>
                <th>W (p95)</th>
                <th>L</th>
                <th>Lq</th>
                <th>Потери</th>
                <th>Доступность</th>
            </tr>
    """

    for _, row in df.iterrows():
        scen = row['scenario']
        ru_name = name_map.get(scen, scen)
        
        w_mean = format_ci(row['W_mean_mean'], row['W_mean_ci_lo'], row['W_mean_ci_hi'])
        w_p95 = format_ci(row['W_p95_mean'], row['W_p95_ci_lo'], row['W_p95_ci_hi'])
        L = format_ci(row['L_mean'], row['L_ci_lo'], row['L_ci_hi'])
        Lq = format_ci(row['Lq_mean'], row['Lq_ci_lo'], row['Lq_ci_hi'])
        
        # Потери и доступность лучше выводить в процентах
        loss_mean = row['lost_rate_mean'] * 100
        loss_lo = row['lost_rate_ci_lo'] * 100
        loss_hi = row['lost_rate_ci_hi'] * 100
        loss_str = format_ci(loss_mean, loss_lo, loss_hi, decimals=1) + "%"
        
        avail_mean = row['availability_mean'] * 100
        avail_lo = row['availability_ci_lo'] * 100
        avail_hi = row['availability_ci_hi'] * 100
        avail_str = format_ci(avail_mean, avail_lo, avail_hi, decimals=1) + "%"

        html_content += f"""
            <tr>
                <td class="left"><b>{ru_name}</b></td>
                <td>{w_mean}</td>
                <td>{w_p95}</td>
                <td>{L}</td>
                <td>{Lq}</td>
                <td>{loss_str}</td>
                <td>{avail_str}</td>
            </tr>
        """

    html_content += """
        </table>
        <p><i>* W — сквозная задержка; L — среднее число запросов в системе; Lq — средняя длина очереди.</i></p>
    </body>
    </html>
    """
    
    with open('summary_table.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    print("Готово! Откройте 'summary_table.html' и скопируйте в Word.")

if __name__ == '__main__':
    main()