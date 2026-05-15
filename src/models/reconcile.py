"""Hierarchical reconciliation: bottom-up and MinT with a shrunk covariance."""
import numpy as np
import pandas as pd


def summing_matrix(bottom: pd.DataFrame) -> np.ndarray:
    """Rows: total, regions, stores, then bottom (store, product) series."""
    blocks = [np.ones((1, len(bottom)))]
    for col in ("region", "store"):
        blocks.append(pd.get_dummies(bottom[col]).to_numpy(float).T)
    blocks.append(np.eye(len(bottom)))
    return np.vstack(blocks)


def bottom_up(S: np.ndarray, base: np.ndarray) -> np.ndarray:
    return S @ base[-S.shape[1]:]


def mint(S: np.ndarray, base: np.ndarray, resid: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    """base: (n_series, horizon); resid: (n_series, n_obs)."""
    cov = np.cov(resid)
    W = shrink * np.diag(np.diag(cov)) + (1 - shrink) * cov + 1e-6 * np.eye(len(cov))
    Wi_S = np.linalg.solve(W, S)
    G = np.linalg.solve(S.T @ Wi_S, Wi_S.T)
    return S @ (G @ base)
