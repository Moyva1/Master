#!/usr/bin/env python3
"""
add_gaussian_noise.py
Добавляет гауссов шум к числовым колонкам CSV-файла.
"""
import argparse
import numpy as np
import pandas as pd


def add_gaussian_noise(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    scale: float = 0.05,
    relative_to: str = "std",
    clip_to_range: bool = True,
    non_negative: bool = False,
    keep_dtype: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.copy()

    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        # оставляем только реально числовые и присутствующие
        columns = [c for c in columns
                   if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    for col in columns:
        s = df[col]
        mask = s.notna()
        if not mask.any():
            continue

        # --- 1. масштаб шума ---
        if relative_to == "std":
            base = s.std()
        elif relative_to == "mean":
            base = s.mean()
        elif relative_to == "range":
            base = s.max() - s.min()
        elif relative_to == "iqr":
            base = s.quantile(0.75) - s.quantile(0.25)
        else:
            raise ValueError(f"relative_to={relative_to!r}")

        if not np.isfinite(base) or base == 0:
            base = 1.0
        sigma = scale * base

        # --- 2. гауссов шум ---
        n_valid = int(mask.sum())
        noise = rng.normal(loc=0.0, scale=sigma, size=n_valid)

        # --- 3. добавление ---
        new_values = s.to_numpy(dtype=float, copy=True)
        new_values[mask.to_numpy()] += noise

        # --- 4. ограничения ---
        if clip_to_range:
            new_values = np.clip(new_values, s.min(), s.max())
        if non_negative:
            new_values = np.maximum(new_values, 0.0)

        # --- 5. восстановление типа ---
        if keep_dtype and pd.api.types.is_integer_dtype(s):
            new_values = np.round(new_values).astype(s.dtype)
            # NaN в int-колонке сохраняем через nullable-тип
            if s.isna().any():
                new_values = pd.array(new_values, dtype="Int64")
        df[col] = new_values

    return df


def main():
    ap = argparse.ArgumentParser(description="Add Gaussian noise to numeric CSV columns")
    ap.add_argument("input",  help="входной CSV")
    ap.add_argument("output", help="выходной CSV")
    ap.add_argument("--columns", nargs="*", default=None,
                    help="колонки для шума (по умолчанию все числовые)")
    ap.add_argument("--scale", type=float, default=0.05,
                    help="доля от std (по умолчанию 0.05 = 5%%)")
    ap.add_argument("--relative-to", choices=["std","mean","range","iqr"],
                    default="std")
    ap.add_argument("--no-clip", action="store_true",
                    help="не клиппить в исходный диапазон")
    ap.add_argument("--non-negative", action="store_true",
                    help="запретить отрицательные значения")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sep", default=",")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--decimal", default=".")
    args = ap.parse_args()

    df = pd.read_csv(args.input, sep=args.sep,
                     encoding=args.encoding, decimal=args.decimal)

    print("До шума:")
    print(df.describe().T[["mean","std","min","max"]])

    df_noisy = add_gaussian_noise(
        df,
        columns=args.columns,
        scale=args.scale,
        relative_to=args.relative_to,
        clip_to_range=not args.no_clip,
        non_negative=args.non_negative,
        seed=args.seed,
    )

    df_noisy.to_csv(args.output, sep=args.sep,
                    encoding=args.encoding, decimal=args.decimal, index=False)

    print("\nПосле шума:")
    print(df_noisy.describe().T[["mean","std","min","max"]])
    print(f"\nСохранено: {args.output}")


if __name__ == "__main__":
    main()