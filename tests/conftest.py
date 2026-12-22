"""Shared fixtures: a small slice of the real M5 data (see tests/data/README.md)."""
from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"


def load_sample() -> pd.DataFrame:
    return pd.read_parquet(DATA / "m5_sample.parquet")


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    return load_sample()


@pytest.fixture(scope="session")
def sample_future() -> pd.DataFrame:
    return pd.read_parquet(DATA / "m5_sample_future.parquet")


def make_toolbox(hist: pd.DataFrame):
    from src.agent.tools import Toolbox

    back = hist.assign(seasonal_naive=hist["sales"] + 1, ets=hist["sales"] + 2,
                       lightgbm=hist["sales"] * 1.1)
    fc = hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=28)]
    return Toolbox(hist, back, fc.assign(forecast=5.0, lower=2.0, upper=9.0))
