import numpy as np

from src.models.uncertainty import conformal_radius, interval


def test_conformal_coverage() -> None:
    rng = np.random.default_rng(0)
    pred = np.full(4000, 20.0)
    y = rng.poisson(20, 4000).astype(float)
    lo, hi = interval(pred, conformal_radius(y[:2000], pred[:2000]))
    assert np.mean((y[2000:] >= lo[2000:]) & (y[2000:] <= hi[2000:])) >= 0.87
