"""Leakage-safe features: every demand feature is shifted by at least `horizon` days."""
import numpy as np
import pandas as pd

from src.config import HORIZON

KEYS = ["store", "product"]


def build_features(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True).copy()
    # censored (stockout) days are not true demand
    observed = df["sales"].where(df["stockout"] == 0)
    g = observed.groupby([df["store"], df["product"]])
    for lag in (0, 7, 14, 28):
        df[f"lag_{horizon + lag}"] = g.shift(horizon + lag)
    for w in (7, 28):
        df[f"roll_mean_{w}"] = g.transform(
            lambda s, w=w: s.shift(horizon).rolling(w, min_periods=1).mean())
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.dayofyear
    # cold start: a new product borrows signal from these codes plus price
    for col in ("region", "store", "category", "product"):
        df[f"{col}_code"] = df[col].str[1:].astype(np.int16)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    prefixes = ("lag_", "roll_")
    named = ["dow", "month", "doy", "price", "promo", "holiday"]
    return [c for c in df.columns if c.startswith(prefixes) or c.endswith("_code")] + named
