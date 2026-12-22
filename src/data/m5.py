"""Download the M5 (Walmart) sales data and turn a subset into tidy daily series.

Source: M5 Forecasting Accuracy data, Zenodo record 10.5281/zenodo.12636070 (CC BY 4.0),
a mirror of the Kaggle M5 competition data provided by Walmart.

Writes data/sales.parquet (history) and data/future.parquet (the next HORIZON days, with
the real calendar and listed prices but no sales).
"""
import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import HORIZON

URL = "https://zenodo.org/records/12636070/files/m5-forecasting-accuracy.zip"
SHA256 = "0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5"
RAW = Path("data/raw/m5-forecasting-accuracy.zip")
DISCOUNT_DROP = 0.05  # price at least 5% below the recent regular price
REGULAR_WINDOW = 56  # days used to define the recent regular (maximum) price

COLUMNS = ["date", "region", "store", "category", "product", "sales", "price", "discount",
           "event", "snap"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(path: Path = RAW, url: str = URL, expected: str = SHA256) -> Path:
    """Download the archive once and verify its SHA-256 checksum."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print("downloading", url)
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"checksum mismatch for {path}: {actual} != {expected}; "
                         "delete the file and download it again")
    return path


def select_series(wide: pd.DataFrame, stores: list[str] | None, items_per_category: int,
                  day_cols: list[str]) -> pd.DataFrame:
    """Keep the chosen stores and the best-selling items of each category."""
    if stores:
        wide = wide[wide["store_id"].isin(stores)]
    totals = wide.groupby(["cat_id", "item_id"])[day_cols].sum().sum(axis=1)
    top = (totals.sort_values(ascending=False).groupby(level="cat_id")
           .head(items_per_category).index.get_level_values("item_id"))
    return wide[wide["item_id"].isin(top)]


def to_long(wide: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Daily rows per store and item, from the first week the item had a listed price.

    `wide` holds the id columns and one column per day (d_1, d_2, ...). Days present in
    `calendar` but not in `wide` are future days with no sales.
    """
    ids = ["item_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    long = wide[ids + day_cols].melt(id_vars=ids, var_name="d", value_name="sales")
    future = calendar.loc[~calendar["d"].isin(day_cols), "d"]
    if len(future):
        keys = wide[ids].drop_duplicates()
        long = pd.concat([long, keys.merge(pd.DataFrame({"d": future}), how="cross")],
                         ignore_index=True)
    cal = calendar[["d", "date", "wm_yr_wk", "event_name_1", "snap_CA", "snap_TX", "snap_WI"]]
    long = long.merge(cal, on="d").merge(prices, on=["store_id", "item_id", "wm_yr_wk"],
                                         how="left")
    # no listed price means the item was not on sale in that store yet
    long = long.dropna(subset=["sell_price"])
    long["date"] = pd.to_datetime(long["date"])
    long = long.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    snap = np.select([long["state_id"] == s for s in ("CA", "TX", "WI")],
                     [long[f"snap_{s}"] for s in ("CA", "TX", "WI")], 0)
    regular = (long.groupby(["store_id", "item_id"])["sell_price"]
               .transform(lambda s: s.shift(1).rolling(REGULAR_WINDOW, min_periods=1).max()))
    discount = long["sell_price"] < (1 - DISCOUNT_DROP) * regular
    return pd.DataFrame({
        "date": long["date"], "region": long["state_id"], "store": long["store_id"],
        "category": long["cat_id"], "product": long["item_id"], "sales": long["sales"],
        "price": long["sell_price"], "discount": discount.astype(int),
        "event": long["event_name_1"].notna().astype(int), "snap": snap.astype(int),
    })[COLUMNS]


def prepare(archive: Path, stores: list[str] | None, items_per_category: int,
            days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(archive) as z:
        calendar = pd.read_csv(z.open("calendar.csv"))
        wide = pd.read_csv(z.open("sales_train_evaluation.csv"))
        prices = pd.read_csv(z.open("sell_prices.csv"))
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    keep = day_cols[-days:]
    first, last = int(keep[0][2:]), int(keep[-1][2:])
    wide = select_series(wide, stores, items_per_category, keep)
    # earlier days are loaded only so the rolling regular price has a full window
    context = day_cols[max(0, first - 1 - REGULAR_WINDOW):first - 1]
    wanted = {*context, *keep, *(f"d_{last + h}" for h in range(1, HORIZON + 1))}
    df = to_long(wide[["item_id", "cat_id", "store_id", "state_id", *context, *keep]],
                 calendar[calendar["d"].isin(wanted)], prices)
    dates = pd.to_datetime(calendar.set_index("d")["date"])
    start, end = dates[keep[0]], dates[keep[-1]]
    hist = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    hist["sales"] = hist["sales"].astype(int)
    future = df[df["date"] > end].drop(columns="sales")
    return hist.reset_index(drop=True), future.reset_index(drop=True)


SAMPLE_STORES = ["CA_1", "TX_1"]
SAMPLE_PRODUCTS = ["FOODS_3_090", "HOBBIES_1_348", "HOUSEHOLD_1_110"]
SAMPLE_DIR = Path("tests/data")


def write_sample(hist: pd.DataFrame, future: pd.DataFrame, days: int = 400,
                 out: Path = SAMPLE_DIR) -> None:
    """Save a small slice of the real data for the tests and CI."""
    def pick(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["store"].isin(SAMPLE_STORES) & df["product"].isin(SAMPLE_PRODUCTS)]

    start = hist["date"].max() - pd.Timedelta(days=days - 1)
    out.mkdir(parents=True, exist_ok=True)
    pick(hist[hist["date"] >= start]).to_parquet(out / "m5_sample.parquet", index=False)
    pick(future).to_parquet(out / "m5_sample_future.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stores", nargs="*", default=None,
                        help="store ids such as CA_1 TX_2 (default: all 10 stores)")
    parser.add_argument("--items-per-category", type=int, default=15)
    parser.add_argument("--days", type=int, default=1095, help="days of history to keep")
    parser.add_argument("--write-test-sample", action="store_true",
                        help="also refresh the small real sample in tests/data")
    args = parser.parse_args()
    hist, future = prepare(download(), args.stores, args.items_per_category, args.days)
    out = Path("data")
    hist.to_parquet(out / "sales.parquet", index=False)
    future.to_parquet(out / "future.parquet", index=False)
    if args.write_test_sample:
        write_sample(hist, future)
    print("history", hist.shape, "future", future.shape)


if __name__ == "__main__":
    main()
