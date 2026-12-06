import pandas as pd
import numpy as np


def add_gaussian_noise(df, columns=None, mean=0.0, std=0.01, seed=None):
    """
    Добавляет гауссов шум к числовым колонкам DataFrame.

    :param df: DataFrame
    :param columns: список колонок (None = все числовые)
    :param mean: среднее шума
    :param std: стандартное отклонение шума
    :param seed: seed для воспроизводимости
    :return: новый DataFrame с шумом
    """
    if seed is not None:
        np.random.seed(seed)

    df_noisy = df.copy()
    if columns is None:
        columns = df_noisy.select_dtypes(include=[np.number]).columns.tolist()

    for col in columns:
        noise = np.random.normal(mean, std, size=len(df_noisy))
        df_noisy[col] = df_noisy[col] + noise

    return df_noisy

#------------------------------
df = pd.read_csv('test.csv')

# Шум ко всем числовым колонкам
noisy = add_gaussian_noise(df, std=0.25, seed=42)
noisy.to_csv('train_noisy.csv', index=False)