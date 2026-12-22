"""Train on all history and forecast the next HORIZON days.

Future rows come from data/future.parquet: the real M5 calendar (events, SNAP days) and
the prices Walmart listed for those weeks. Sales for those days are unknown.
"""
import pandas as pd

from src.config import HORIZON
from src.features.build import KEYS, build_features
from src.models.forecasters import LightGBM
from src.models.uncertainty import conformal_radius, interval


def forecast_rows(hist: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for the first HORIZON future days of every series in the history."""
    end = hist["date"].max()
    future = future[(future["date"] > end) & (future["date"] <= end + pd.Timedelta(days=HORIZON))]
    series = hist[KEYS].drop_duplicates()
    future = future.merge(series, on=KEYS)
    full = build_features(pd.concat([hist, future.assign(sales=float("nan"))],
                                    ignore_index=True))
    return full


def main() -> None:
    hist = pd.read_parquet("data/sales.parquet")
    end = hist["date"].max()
    full = forecast_rows(hist, pd.read_parquet("data/future.parquet"))
    train, test = full[full["date"] <= end], full[full["date"] > end].copy()
    test["forecast"] = LightGBM().predict(train, test)
    back = pd.read_parquet("reports/predictions.parquet")
    radius = conformal_radius(back["sales"].to_numpy(), back["lightgbm"].to_numpy())
    test["lower"], test["upper"] = interval(test["forecast"].to_numpy(), radius)
    cols = ["date", *KEYS, "region", "category", "price", "discount", "event", "snap",
            "forecast", "lower", "upper"]
    test[cols].to_parquet("reports/forecast.parquet", index=False)
    print("saved reports/forecast.parquet", len(test))


if __name__ == "__main__":
    main()
