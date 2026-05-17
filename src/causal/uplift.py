"""Promotion uplift by double ML (partially linear model on log sales).

Caveats: assumes no unobserved confounders. Price is excluded from controls because the
discount is part of the promotion, so this is the total promo effect.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict


def promo_uplift(df: pd.DataFrame) -> dict[str, float]:
    d = df[df["stockout"] == 0]
    X = d[["store_code", "product_code", "dow", "month", "holiday"]]
    y, t = np.log1p(d["sales"].to_numpy(float)), d["promo"].to_numpy(float)
    model = lgb.LGBMRegressor(n_estimators=150, verbose=-1, random_state=42)
    ry = y - cross_val_predict(model, X, y, cv=3)
    rt = t - cross_val_predict(model, X, t, cv=3)
    theta = float(rt @ ry / (rt @ rt))
    se = float(np.sqrt(np.sum(rt**2 * (ry - theta * rt) ** 2)) / (rt @ rt))
    return {"uplift_pct": float(np.expm1(theta) * 100),
            "ci_low_pct": float(np.expm1(theta - 1.96 * se) * 100),
            "ci_high_pct": float(np.expm1(theta + 1.96 * se) * 100)}
