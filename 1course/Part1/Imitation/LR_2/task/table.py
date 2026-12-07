import pandas as pd
import numpy as np
import os

def main():
    df = pd.read_csv('lab2_results.csv')
    
    html = """
    <html><head><meta charset="utf-8">
    <style>
        table { border-collapse: collapse; width: 100%; max-width: 900px; font-family: Arial; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }
        th { background-color: #f4f4f4; }
        .good { color: green; }
        .bad { color: red; font-weight: bold; }
        .row-head { text-align: left; font-weight: bold; background-color: #f9f9f9; }
    </style></head><body>
    <h2>Таблица 1 — Результаты оценки устойчивости классификатора (Вариант 8)</h2>
    <table>
        <tr>
            <th>Тип возмущения</th>
            <th>Уровень</th>
            <th>Accuracy</th>
            <th>Macro-F1</th>
            <th>Balanced Acc</th>
        </tr>
    """
    
    types_ru = {
        'gaussian': 'Гауссовский шум (σ)',
        'missing': 'Пропуски (доля)',
        'mask': 'Локальная маска (доля)',
        'quantization': 'Квантизация (уровни)'
    }

    for n_type in ['gaussian', 'missing', 'mask', 'quantization']:
        sub = df[df['noise_type'] == n_type]
        levels = sorted(sub['level'].unique())
        
        # Для квантизации выводим в обратном порядке (от 16 к 2)
        if n_type == 'quantization':
            levels = sorted(levels, reverse=True)

        for i, lvl in enumerate(levels):
            lvl_data = sub[sub['level'] == lvl]
            
            acc_m = lvl_data['accuracy'].mean()
            f1_m = lvl_data['macro_f1'].mean()
            bal_m = lvl_data['balanced_accuracy'].mean()
            
            # Проверяем, пройден ли порог (0.85)
            status = "class='good'" if acc_m >= 0.85 else "class='bad'"
            
            # Выводим название типа только для первой строки группы
            type_cell = f"<td rowspan='{len(levels)}' class='row-head'>{types_ru[n_type]}</td>" if i == 0 else ""
            
            html += f"""
            <tr>
                {type_cell}
                <td>{lvl}</td>
                <td {status}>{acc_m:.4f}</td>
                <td>{f1_m:.4f}</td>
                <td>{bal_m:.4f}</td>
            </tr>
            """
            
    html += """
    </table>
    <p><i>* Зеленым выделены уровни, где средняя точность выше установленного порога 85%. Красным — ниже порога.</i></p>
    </body></html>
    """
    
    with open('lab2_table.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print("Готово! Таблица сохранена в lab2_table.html")

if __name__ == '__main__':
    main()