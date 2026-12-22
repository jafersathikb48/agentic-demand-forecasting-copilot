import numpy as np
import pandas as pd
import pytest

from src.config import N_FOLDS
from src.data.m5 import download, to_long
from src.evaluation.backtest import rolling_folds
from src.evaluation.metrics import bias, mase, pinball, rmse, wape
from src.features.build import build_features
from src.forecast import forecast_rows


def test_no_leakage(sample: pd.DataFrame) -> None:
    df = sample
    changed = df.copy()
    cutoff = df["date"].max() - pd.Timedelta(days=28)
    changed.loc[changed["date"] > cutoff, "sales"] = 9999
    a, b = build_features(df), build_features(changed)
    cols = [c for c in a.columns if c.startswith(("lag_", "roll_"))]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_metrics() -> None:
    assert wape([10, 10], [8, 12]) == 0.2
    assert bias([10, 10], [11, 11]) == 0.1
    assert np.isclose(pinball([10], [8], 0.9), 1.8)
    assert np.isclose(rmse([0, 0], [3, 4]), np.sqrt(12.5))
    assert np.isclose(mase([10, 10], [9, 11], np.arange(1, 15)), 1 / 7)


def test_folds_do_not_overlap(sample: pd.DataFrame) -> None:
    folds = list(rolling_folds(sample))
    assert len(folds) == N_FOLDS
    for train, test in folds:
        assert train["date"].max() < test["date"].min()


def test_forecast_rows_cover_the_horizon(sample: pd.DataFrame,
                                         sample_future: pd.DataFrame) -> None:
    full = forecast_rows(sample, sample_future)
    end = sample["date"].max()
    test = full[full["date"] > end]
    n_series = sample.groupby(["store", "product"]).ngroups
    assert len(test) == n_series * 28 and test["sales"].isna().all()
    assert test["lag_28"].notna().all()  # every lag still points into the history
    assert test["price"].notna().all()


def _raw_m5() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    wide = pd.DataFrame({"item_id": ["FOODS_1_001", "FOODS_1_002"], "cat_id": "FOODS",
                         "store_id": ["CA_1", "TX_1"], "state_id": ["CA", "TX"],
                         "d_1": [0, 4], "d_2": [0, 5], "d_3": [3, 6], "d_4": [2, 7]})
    calendar = pd.DataFrame({
        "d": [f"d_{i}" for i in range(1, 6)],
        "date": pd.date_range("2016-01-01", periods=5).strftime("%Y-%m-%d"),
        "wm_yr_wk": [1, 1, 2, 2, 3], "event_name_1": [None, "SuperBowl", None, None, None],
        "snap_CA": [1, 0, 0, 0, 0], "snap_TX": [0, 1, 1, 0, 0], "snap_WI": 0})
    prices = pd.DataFrame({"store_id": ["CA_1", "CA_1", "TX_1", "TX_1", "TX_1"],
                           "item_id": ["FOODS_1_001", "FOODS_1_001"] + ["FOODS_1_002"] * 3,
                           "wm_yr_wk": [2, 3, 1, 2, 3], "sell_price": [2.0, 2.0, 10, 9, 10]})
    return wide, calendar, prices


def test_m5_to_long() -> None:
    df = to_long(*_raw_m5())
    ca = df[df["store"] == "CA_1"]
    # FOODS_1_001 had no listed price in week 1, so it starts on day 3
    assert ca["date"].min() == pd.Timestamp("2016-01-03") and len(ca) == 3
    tx = df[df["store"] == "TX_1"].set_index("date")
    assert tx["snap"].tolist() == [0, 1, 1, 0, 0]  # TX flag, not the CA one
    assert tx["event"].tolist() == [0, 1, 0, 0, 0]
    assert tx["discount"].tolist() == [0, 0, 1, 1, 0]  # 9 is 10% below the regular 10
    assert np.isnan(tx["sales"].iloc[-1])  # day 5 is a future day
    assert (df["region"] == df["store"].str[:2]).all()


def test_download_rejects_bad_checksum(tmp_path) -> None:
    path = tmp_path / "m5.zip"
    path.write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="checksum"):
        download(path, expected="0" * 64)
