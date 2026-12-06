import pandas as pd
import numpy as np
import os

# ИСПРАВЛЕННЫЕ Теоретические значения для варианта 8 (без отказов, f=0)
theory_data = {
    'C_base':       {'name': 'Центр (M/M/1)',           'W': 2.5400, 'L': 1.5000, 'Lq': 0.9000},
    'P_sep_eq':     {'name': 'Отдельные (равные)',      'W': 10.0400, 'L': 6.0000, 'Lq': 3.6000},
    'P_com_eq':     {'name': 'Общая (равные)',          'W': 4.7576, 'L': 2.8300, 'Lq': 0.4305}, # ИСПРАВЛЕНО
    'P_sep_extra':  {'name': 'Отдельные (доп. мощн.)',  'W': 5.9224, 'L': 3.5300, 'Lq': 1.6540}, # ИСПРАВЛЕНО
    'P_com_extra':  {'name': 'Общая (доп. мощн.)',      'W': 3.3777, 'L': 2.0000, 'Lq': 0.1276}  # ИСПРАВЛЕНО
}

def main():
    if not os.path.exists('summary.csv'):
        print("Ошибка: файл summary.csv не найден. Запустите lab1.py!")
        return

    df = pd.read_csv('summary.csv')
    html_content = """
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            table { border-collapse: collapse; width: 100%; max-width: 900px; box-shadow: 0 1px 3px rgba(0,0,0,0.2); }
            th, td { border: 1px solid #dddddd; padding: 8px 12px; text-align: center; }
            th { background-color: #f4f4f4; font-weight: bold; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            .good { color: green; font-weight: bold; }
            .bad { color: red; font-weight: bold; }
        </style>
    </head>
    <body>
        <h2>Таблица 1 — Сравнение аналитических ориентиров и результатов симуляции (f=0)</h2>
        <table>
            <tr>
                <th>Архитектура</th>
                <th>Метрика</th>
                <th>Теория</th>
                <th>Симуляция (Среднее)</th>
                <th>Отн. ошибка, %</th>
            </tr>
    """

    for scenario, t_info in theory_data.items():
        sub = df[df['scenario'] == scenario]
        if sub.empty:
            continue
            
        sim_W = sub['W_mean_mean'].values[0]
        sim_L = sub['L_mean'].values[0]
        sim_Lq = sub['Lq_mean'].values[0]
        
        err_W = abs(sim_W - t_info['W']) / t_info['W'] * 100
        err_L = abs(sim_L - t_info['L']) / t_info['L'] * 100
        err_Lq = abs(sim_Lq - t_info['Lq']) / t_info['Lq'] * 100
        
        color_W = 'class="good"' if err_W < 5.0 else 'class="bad"'
        color_L = 'class="good"' if err_L < 5.0 else 'class="bad"'
        color_Lq = 'class="good"' if err_Lq < 8.0 else 'class="bad"' # Для очередей допустима ошибка чуть больше из-за дисперсии

        html_content += f"""
            <tr>
                <td rowspan="3"><b>{t_info['name']}</b></td>
                <td>W (с сетью)</td>
                <td>{t_info['W']:.4f}</td>
                <td>{sim_W:.4f}</td>
                <td {color_W}>{err_W:.1f}%</td>
            </tr>
            <tr>
                <td>L</td>
                <td>{t_info['L']:.4f}</td>
                <td>{sim_L:.4f}</td>
                <td {color_L}>{err_L:.1f}%</td>
            </tr>
            <tr>
                <td>Lq</td>
                <td>{t_info['Lq']:.4f}</td>
                <td>{sim_Lq:.4f}</td>
                <td {color_Lq}>{err_Lq:.1f}%</td>
            </tr>
        """
        
        print(f"{t_info['name']}: W err={err_W:.1f}%, L err={err_L:.1f}%, Lq err={err_Lq:.1f}%")

    html_content += """
        </table>
        <p><i>* Зеленым выделены ошибки в пределах статистической погрешности (менее 5-8%), что подтверждает корректность модели.</i></p>
    </body>
    </html>
    """

    with open('theory_vs_practice.html', 'w', encoding='utf-8') as f:
        f.write(html_content)

    print("\nГотово! Откройте файл 'theory_vs_practice.html' в браузере.")

if __name__ == '__main__':
    main()