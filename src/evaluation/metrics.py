"""Forecast accuracy metrics."""
import numpy as np
from numpy.typing import ArrayLike


def wape(y: ArrayLike, f: ArrayLike) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / max(np.abs(y).sum(), 1e-9))


def rmse(y: ArrayLike, f: ArrayLike) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(f, float)) ** 2)))


def bias(y: ArrayLike, f: ArrayLike) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / max(y.sum(), 1e-9))


def mase(y: ArrayLike, f: ArrayLike, train: ArrayLike, season: int = 7) -> float:
    train = np.asarray(train, float)
    scale = np.mean(np.abs(train[season:] - train[:-season]))
    err = np.mean(np.abs(np.asarray(y, float) - np.asarray(f, float)))
    return float(err / max(scale, 1e-9))


def pinball(y: ArrayLike, q_pred: ArrayLike, q: float) -> float:
    d = np.asarray(y, float) - np.asarray(q_pred, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))
