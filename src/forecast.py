"""Train on all history and forecast the next HORIZON days.

Future rows assume no promotions and the last known regular (non-promotion) price.
"""
import numpy as np
import pandas as pd

from src.config import HORIZON
from src.features.build import KEYS, build_features
from src.models.forecasters import LightGBM
from src.models.uncertainty import conformal_radius, interval


def future_frame(hist: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """One row per series and future day, with no promotion and the last regular price."""
    end = hist["date"].max()
    ordered = hist.sort_values("date")
    last = ordered.groupby(KEYS, as_index=False).tail(1).set_index(KEYS)
    # a promotion day carries a discounted price, so use the last non-promotion price
    regular = ordered[ordered["promo"] == 0].groupby(KEYS)["price"].last()
    last["price"] = regular.reindex(last.index).fillna(last["price"])
    last = last.reset_index()
    future = pd.concat([last.assign(date=end + pd.Timedelta(days=h))
                        for h in range(1, horizon + 1)], ignore_index=True)
    md = future["date"].dt.strftime("%m-%d")
    future["holiday"] = ((md >= "12-20") | (md <= "01-02")).astype(int)
    return future.assign(promo=0, stockout=0, sales=np.nan)


def main() -> None:
    hist = pd.read_parquet("data/sales.parquet")
    end = hist["date"].max()
    full = build_features(pd.concat([hist, future_frame(hist)], ignore_index=True))
    train, test = full[full["date"] <= end], full[full["date"] > end].copy()
    test["forecast"] = LightGBM().predict(train, test)
    back = pd.read_parquet("reports/predictions.parquet")
    back = back[back["stockout"] == 0]
    radius = conformal_radius(back["sales"].to_numpy(), back["lightgbm"].to_numpy())
    test["lower"], test["upper"] = interval(test["forecast"].to_numpy(), radius)
    cols = ["date", *KEYS, "category", "price", "promo", "holiday", "forecast", "lower", "upper"]
    test[cols].to_parquet("reports/forecast.parquet", index=False)
    print("saved reports/forecast.parquet", len(test))


if __name__ == "__main__":
    main()
