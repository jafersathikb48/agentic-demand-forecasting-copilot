import numpy as np

from src.evaluation.metrics import bias, pinball, wape


def test_metrics() -> None:
    assert wape([10, 10], [8, 12]) == 0.2
    assert bias([10, 10], [11, 11]) == 0.1
    assert np.isclose(pinball([10], [8], 0.9), 1.8)
