import numpy as np
import pandas as pd

from src.data.generate_synthetic import generate
from src.evaluation.backtest import rolling_folds
from src.evaluation.metrics import bias, mase, pinball, rmse, wape
from src.features.build import build_features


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
    assert len(folds) == 5
    for train, test in folds:
        assert train["date"].max() < test["date"].min()
