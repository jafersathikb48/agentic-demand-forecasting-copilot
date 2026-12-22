"""Rolling-origin backtest."""
from collections.abc import Iterator

import pandas as pd

from src.config import HORIZON, N_FOLDS


def rolling_folds(df: pd.DataFrame, n_folds: int = N_FOLDS,
                  horizon: int = HORIZON) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    end = df["date"].max()
    for k in range(n_folds, 0, -1):
        cutoff = end - pd.Timedelta(days=k * horizon)
        test_end = cutoff + pd.Timedelta(days=horizon)
        yield df[df["date"] <= cutoff], df[(df["date"] > cutoff) & (df["date"] <= test_end)]
