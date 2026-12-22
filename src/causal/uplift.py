"""Price-reduction uplift by double ML (partially linear model on log sales).

The treatment is the `discount` flag: the price is at least 5% below the item's recent
regular price. Caveats: assumes no unobserved confounders, and price is excluded from the
controls because it defines the treatment.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from src.config import SEED


def discount_uplift(df: pd.DataFrame) -> dict[str, float]:
    X = df[["store_code", "product_code", "dow", "month", "event", "snap"]]
    y, t = np.log1p(df["sales"].to_numpy(float)), df["discount"].to_numpy(float)
    model = lgb.LGBMRegressor(n_estimators=150, verbose=-1, random_state=SEED)
    ry = y - cross_val_predict(model, X, y, cv=3)
    rt = t - cross_val_predict(model, X, t, cv=3)
    theta = float(rt @ ry / (rt @ rt))
    se = float(np.sqrt(np.sum(rt**2 * (ry - theta * rt) ** 2)) / (rt @ rt))
    return {"uplift_pct": float(np.expm1(theta) * 100),
            "ci_low_pct": float(np.expm1(theta - 1.96 * se) * 100),
            "ci_high_pct": float(np.expm1(theta + 1.96 * se) * 100)}
