"""Split conformal intervals with locally scaled residuals."""
import numpy as np


def scale(pred: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(pred, 1.0))


def conformal_radius(y: np.ndarray, pred: np.ndarray, alpha: float = 0.1) -> float:
    scores = np.abs(y - pred) / scale(pred)
    level = min(1.0, np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores))
    return float(np.quantile(scores, level, method="higher"))


def interval(pred: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    half = radius * scale(pred)
    return np.clip(pred - half, 0, None), pred + half
