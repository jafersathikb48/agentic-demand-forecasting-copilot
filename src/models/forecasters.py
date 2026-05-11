"""Forecasters behind one interface: predict(train, test) -> array aligned to test rows."""
import warnings
from typing import Protocol

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import HORIZON
from src.features.build import KEYS


class Forecaster(Protocol):
    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray: ...


class SeasonalNaive:
    """Mean of the last four same-weekday observations."""

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        keys = KEYS + ["dow"]
        table = train.sort_values("date").groupby(keys)["sales"].apply(
            lambda s: s.tail(4).mean()).rename("f").reset_index()
        return test[keys].merge(table, on=keys, how="left")["f"].fillna(0).to_numpy()


def ets_series(y: np.ndarray, horizon: int) -> np.ndarray:
    if len(y) < 28:
        return np.full(horizon, y.mean() if len(y) else 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y[-365:], seasonal="add", seasonal_periods=7,
                                   initialization_method="estimated").fit()
    return np.clip(fit.forecast(horizon), 0, None)


class ETS:
    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        history = {k: g["sales"].to_numpy(float) for k, g in train.groupby(KEYS)}
        out = pd.Series(0.0, index=test.index)
        start = train["date"].max()
        for key, g in test.groupby(KEYS):
            steps = (g["date"] - start).dt.days.to_numpy()
            out.loc[g.index] = ets_series(history.get(key, np.array([])), HORIZON)[steps - 1]
        return out.to_numpy()
