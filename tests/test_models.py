import numpy as np
import pandas as pd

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
