import numpy as np
import pandas as pd

from src.config import N_FOLDS
from src.data.generate_synthetic import generate
from src.evaluation.backtest import rolling_folds
from src.evaluation.metrics import bias, mase, pinball, rmse, wape
from src.features.build import build_features
from src.forecast import future_frame


def test_no_leakage() -> None:
    df = generate(2, 3, 120)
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


def test_folds_do_not_overlap() -> None:
    folds = list(rolling_folds(generate(1, 2, 300)))
    assert len(folds) == N_FOLDS
    for train, test in folds:
        assert train["date"].max() < test["date"].min()


def test_future_rows_use_last_regular_price() -> None:
    hist = generate(1, 2, 60)
    last_day = hist["date"] == hist["date"].max()
    hist.loc[last_day, "promo"] = 1
    hist.loc[last_day, "price"] = 1.0  # a discounted price on the final day
    future = future_frame(hist, horizon=3)
    assert len(future) == 2 * 3
    assert (future["promo"] == 0).all() and future["sales"].isna().all()
    regular = hist[hist["promo"] == 0].sort_values("date").groupby("product")["price"].last()
    assert np.allclose(future.groupby("product")["price"].first(), regular)
