"""Synthetic daily retail demand: region > store > category > product."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import SEED


def generate(n_stores: int = 20, n_products: int = 200, n_days: int = 1095) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2023-01-01", periods=n_days)
    t = np.arange(n_days)
    weekly = 1 + 0.25 * np.isin(dates.dayofweek, [5, 6])
    yearly = 1 + 0.2 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25)
    holiday = ((dates.month == 12) & (dates.day >= 20)) | ((dates.month == 1) & (dates.day <= 2))
    base = rng.gamma(2.0, 4.0, n_products)
    price0 = rng.uniform(20, 500, n_products)
    elasticity = rng.uniform(-2.0, -0.5, n_products)
    trend = rng.normal(0.0001, 0.0002, n_products)
    launch = np.where(rng.random(n_products) < 0.1, rng.integers(700, 1000, n_products), 0)
    store_scale = rng.lognormal(0, 0.3, n_stores)

    frames = []
    for s in range(n_stores):
        for p in range(n_products):
            promo = (rng.random(n_days) < 0.07).astype(int)
            price = price0[p] * (1 - 0.2 * promo) * rng.normal(1, 0.02, n_days)
            mu = (base[p] * store_scale[s] * weekly * yearly * (1 + trend[p] * t)
                  * (price / price0[p]) ** elasticity[p] * (1 + 0.15 * promo) * (1 + 0.4 * holiday))
            demand = rng.poisson(np.clip(mu * rng.gamma(10, 0.1, n_days), 0, None))
            # stockouts censor observed sales
            stockout = rng.random(n_days) < 0.02
            sales = np.where(stockout, (demand * rng.random(n_days)).astype(int), demand)
            live = t >= launch[p]
            frames.append(pd.DataFrame({
                "date": dates[live], "region": f"R{s % 4}", "store": f"S{s:02d}",
                "category": f"C{p % 8}", "product": f"P{p:03d}",
                "sales": sales[live], "price": price[live].round(2), "promo": promo[live],
                "holiday": np.asarray(holiday)[live].astype(int),
                "stockout": stockout[live].astype(int),
            }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stores", type=int, default=20)
    parser.add_argument("--products", type=int, default=200)
    args = parser.parse_args()
    out = Path("data")
    out.mkdir(exist_ok=True)
    df = generate(args.stores, args.products)
    df.to_parquet(out / "sales.parquet", index=False)
    print(df.shape)
