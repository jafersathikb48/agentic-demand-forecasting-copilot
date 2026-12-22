"""Forecasters behind one interface: predict(train, test) -> array aligned to test rows."""
import warnings
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import HORIZON
from src.features.build import KEYS, feature_columns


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
            path = ets_series(history.get(key, np.array([])), max(HORIZON, int(steps.max())))
            out.loc[g.index] = path[steps - 1]
        return out.to_numpy()


class LightGBM:
    """Global model. Stockout rows are censored demand, so they are dropped by default."""

    def __init__(self, quantile: float | None = None, drop_censored: bool = True) -> None:
        self.quantile, self.drop_censored = quantile, drop_censored

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        if self.drop_censored:
            train = train[train["stockout"] == 0]
        params: dict = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63,
                        "random_state": 42, "verbose": -1}
        if self.quantile is None:
            params.update(objective="tweedie")
        else:
            params.update(objective="quantile", alpha=self.quantile)
        cols = feature_columns(train)
        model = lgb.LGBMRegressor(**params).fit(train[cols], train["sales"])
        return np.clip(model.predict(test[cols]), 0, None)


class ChronosAdapter:
    """Uses Chronos if installed; otherwise a CLEARLY LABELLED STUB (seasonal-naive).

    Enable: pip install chronos-forecasting torch
    """

    def __init__(self, model_id: str = "amazon/chronos-t5-small") -> None:
        try:
            import torch
            from chronos import ChronosPipeline
            self.pipe = ChronosPipeline.from_pretrained(model_id)
            self.torch, self.is_stub = torch, False
        except (ImportError, OSError):
            self.is_stub = True

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        if self.is_stub:
            return SeasonalNaive().predict(train, test)
        history = {k: g["sales"].to_numpy(float) for k, g in train.groupby(KEYS)}
        out = pd.Series(0.0, index=test.index)
        start = train["date"].max()
        for key, g in test.groupby(KEYS):
            if key not in history:
                continue
            context = self.torch.tensor(history[key][-365:], dtype=self.torch.float32)
            steps = (g["date"] - start).dt.days.to_numpy()
            length = max(HORIZON, int(steps.max()))
            samples = self.pipe.predict(context, prediction_length=length)[0].numpy()
            out.loc[g.index] = np.median(samples, axis=0)[steps - 1]
        return out.to_numpy()
