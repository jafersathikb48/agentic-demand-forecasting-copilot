import numpy as np
import pandas as pd

from src.inventory.policy import reorder_point, safety_stock, simulate
from src.models.forecasters import ETS
from src.models.reconcile import mint, summing_matrix
from src.models.uncertainty import conformal_radius, interval


def test_conformal_coverage() -> None:
    rng = np.random.default_rng(0)
    pred = np.full(4000, 20.0)
    y = rng.poisson(20, 4000).astype(float)
    lo, hi = interval(pred, conformal_radius(y[:2000], pred[:2000]))
    assert np.mean((y[2000:] >= lo[2000:]) & (y[2000:] <= hi[2000:])) >= 0.87


def test_reconciliation_coherent() -> None:
    bottom = pd.DataFrame({"region": ["a", "a", "b"], "store": ["s1", "s2", "s3"]})
    S = summing_matrix(bottom)
    rng = np.random.default_rng(0)
    out = mint(S, rng.random((len(S), 4)), rng.normal(size=(len(S), 50)))
    assert np.allclose(out, S @ out[-3:])


def test_inventory_formulas() -> None:
    assert np.isclose(safety_stock(10, 2, 4, 0, 0.95), 1.6448536 * 4)
    assert np.isclose(reorder_point(10, 2, 4, 0, 0.5), 40)


def test_summing_matrix_shape() -> None:
    bottom = pd.DataFrame({"region": ["a", "a", "b"], "store": ["s1", "s2", "s3"]})
    S = summing_matrix(bottom)
    assert S.shape == (9, 3)  # total + 2 regions + 3 stores + 3 bottom series
    assert S[0].tolist() == [1, 1, 1]


def test_simulation_rates_are_bounded() -> None:
    res = simulate(np.full(60, 5.0), np.full(60, 5.0), 1.0, runs=3)
    assert 0 <= res["fill_rate"] <= 1
    assert 0 <= res["stockout_rate"] <= 1


def test_ets_forecasts_beyond_default_horizon(sample: pd.DataFrame) -> None:
    df = sample[(sample["store"] == "CA_1") & (sample["product"] == "FOODS_3_090")]
    cutoff = df["date"].max() - pd.Timedelta(days=40)
    train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff]
    pred = ETS().predict(train, test)
    assert len(pred) == 40 and np.isfinite(pred).all() and (pred >= 0).all()
