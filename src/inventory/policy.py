"""Safety stock, reorder point, order quantity and a Monte Carlo simulator."""
from statistics import NormalDist

import numpy as np


def safety_stock(mean_d: float, std_d: float, lead: float, lead_std: float,
                 service: float = 0.95) -> float:
    z = NormalDist().inv_cdf(service)
    return float(z * np.sqrt(lead * std_d**2 + mean_d**2 * lead_std**2))


def reorder_point(mean_d: float, std_d: float, lead: float, lead_std: float,
                  service: float = 0.95) -> float:
    return mean_d * lead + safety_stock(mean_d, std_d, lead, lead_std, service)


def order_quantity(mean_d: float, review_days: int = 14) -> float:
    return mean_d * review_days


def simulate(demand: np.ndarray, forecast: np.ndarray, error_std: float, lead: float = 7,
             lead_std: float = 2, service: float = 0.95, runs: int = 50,
             seed: int = 42) -> dict[str, float]:
    """Daily (s, Q) policy with lost sales. Holding cost = 1 per unit per day."""
    rng = np.random.default_rng(seed)
    stockout_days = held = sold = 0.0
    for _ in range(runs):
        stock = reorder_point(forecast[:28].mean(), error_std, lead, lead_std, service)
        pipeline: list[tuple[int, float]] = []
        for day, d in enumerate(demand):
            stock += sum(q for due, q in pipeline if due == day)
            pipeline = [(due, q) for due, q in pipeline if due > day]
            sale = min(stock, d)
            stock -= sale
            sold += sale
            stockout_days += d > sale
            held += stock
            mean_d = float(forecast[day:day + 14].mean())
            rop = reorder_point(mean_d, error_std, lead, lead_std, service)
            if stock + sum(q for _, q in pipeline) <= rop:
                wait = max(1, round(float(rng.normal(lead, lead_std))))
                pipeline.append((day + wait, order_quantity(mean_d)))
    n = runs * len(demand)
    return {"stockout_rate": float(stockout_days / n), "holding_cost": float(held / runs),
            "fill_rate": float(sold / max(runs * demand.sum(), 1e-9))}
