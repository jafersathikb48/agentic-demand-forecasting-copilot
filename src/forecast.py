"""Train on all history and forecast the next HORIZON days.

Future rows assume no promotions and the last known price.
"""
import numpy as np
import pandas as pd

from src.config import HORIZON
from src.features.build import KEYS, build_features
from src.models.forecasters import LightGBM
from src.models.uncertainty import conformal_radius, interval


def main() -> None:
    hist = pd.read_parquet("data/sales.parquet")
    end = hist["date"].max()
    last = hist.sort_values("date").groupby(KEYS, as_index=False).tail(1)
    future = pd.concat([last.assign(date=end + pd.Timedelta(days=h))
                        for h in range(1, HORIZON + 1)])
    md = future["date"].dt.strftime("%m-%d")
    future["holiday"] = ((md >= "12-20") | (md <= "01-02")).astype(int)
    future = future.assign(promo=0, stockout=0, sales=np.nan)
    full = build_features(pd.concat([hist, future], ignore_index=True))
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
