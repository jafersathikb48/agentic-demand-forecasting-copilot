"""Tools the agent can call. Every number in an answer must come from these outputs."""
from typing import Any

import numpy as np
import pandas as pd

from src.config import HORIZON
from src.evaluation.metrics import bias, wape
from src.inventory.policy import order_quantity, reorder_point, safety_stock, simulate

MODELS = ["seasonal_naive", "ets", "lightgbm"]


class Toolbox:
    def __init__(self, history: pd.DataFrame, backtest: pd.DataFrame,
                 forecast: pd.DataFrame) -> None:
        self.history, self.backtest, self.forecast = history, backtest, forecast

    @classmethod
    def load(cls) -> "Toolbox":
        return cls(pd.read_parquet("data/sales.parquet"),
                   pd.read_parquet("reports/predictions.parquet"),
                   pd.read_parquet("reports/forecast.parquet"))

    def default_series(self) -> tuple[str, str]:
        """The first store and product, used when a question names neither."""
        first = self.forecast.sort_values(["store", "product"]).iloc[0]
        return str(first["store"]), str(first["product"])

    def _series(self, df: pd.DataFrame, store: str, product: str) -> pd.DataFrame:
        store, product = str(store).upper(), str(product).upper()
        out = df[(df["store"] == store) & (df["product"] == product)].sort_values("date")
        if out.empty:
            raise ValueError(f"unknown store/product: {store}/{product}")
        return out

    def _error_std(self, store: str, product: str) -> float:
        b = self._series(self.backtest, store, product)
        std = float((b["sales"] - b["lightgbm"]).std())
        return 0.0 if np.isnan(std) else std  # a single observation has no spread

    def get_forecast(self, store: str, product: str, horizon: int = 7) -> dict[str, Any]:
        f = self._series(self.forecast, store, product).head(max(1, min(int(horizon), HORIZON)))
        return {"store": store.upper(), "product": product.upper(), "days": len(f),
                "total_units": round(float(f["forecast"].sum()), 1),
                "daily_mean": round(float(f["forecast"].mean()), 1),
                "daily_lower_mean": round(float(f["lower"].mean()), 1),
                "daily_upper_mean": round(float(f["upper"].mean()), 1)}

    def compare_models(self, segment: str = "all") -> dict[str, Any]:
        b = self.backtest
        segment = str(segment)
        if segment.lower() != "all":
            segment = segment.upper()
            col = next((c for c in ("store", "category", "region")
                        if segment in set(b[c])), None)
            b = b[b[col] == segment] if col else b.iloc[:0]
        if b.empty:
            raise ValueError(f"unknown segment: {segment}")
        scores = {m: {"wape": round(wape(b["sales"], b[m]), 4),
                      "bias": round(bias(b["sales"], b[m]), 4)} for m in MODELS}
        return {"segment": segment, "scores": scores,
                "best_model": min(scores, key=lambda m: scores[m]["wape"])}

    def explain_forecast(self, store: str, product: str) -> dict[str, Any]:
        """Compare next week's inputs with the last 28 days (not a causal attribution)."""
        f = self._series(self.forecast, store, product).head(7)
        h = self._series(self.history, store, product).tail(28)
        recent, ahead = float(h["sales"].mean()), float(f["forecast"].mean())
        return {"store": store.upper(), "product": product.upper(),
                "days_ahead": len(f), "days_recent": len(h),
                "forecast_daily_mean": round(ahead, 1), "recent_daily_mean": round(recent, 1),
                # no recent sales means there is no baseline to compare against
                "change_pct": round((ahead / recent - 1) * 100, 1) if recent > 0 else None,
                "price_next": round(float(f["price"].mean()), 2),
                "price_recent": round(float(h["price"].mean()), 2),
                "discount_days_recent": int(h["discount"].sum()),
                "discount_days_ahead": int(f["discount"].sum()),
                "event_days_ahead": int(f["event"].sum())}

    def simulate_policy(self, store: str, product: str, lead: float = 7, lead_std: float = 2,
                        service: float = 0.95) -> dict[str, Any]:
        if lead <= 0 or lead_std < 0 or not 0 < service < 1:
            raise ValueError("lead must be > 0, lead_std >= 0 and service between 0 and 1")
        b = self._series(self.backtest, store, product).tail(182)
        res = simulate(b["sales"].to_numpy(float), b["lightgbm"].to_numpy(float),
                       self._error_std(store, product), lead, lead_std, service, runs=50)
        return {"store": store.upper(), "product": product.upper(), "lead_days": lead,
                "service_level": service, "days_simulated": len(b),
                "stockout_rate_pct": round(res["stockout_rate"] * 100, 2),
                "fill_rate_pct": round(res["fill_rate"] * 100, 2),
                "holding_cost": round(res["holding_cost"], 1)}

    def recommend_reorders(self, store: str, top: int = 5, lead: float = 7) -> dict[str, Any]:
        store = str(store).upper()
        if lead <= 0:
            raise ValueError("lead must be > 0")
        f = self.forecast[self.forecast["store"] == store]
        if f.empty:
            raise ValueError(f"unknown store: {store}")
        rows = []
        for product, g in f.groupby("product"):
            mean_d = float(np.mean(g.sort_values("date")["forecast"].head(14)))
            std = self._error_std(store, str(product))
            rows.append({"product": product,
                         "reorder_point": round(reorder_point(mean_d, std, lead, 2)),
                         "safety_stock": round(safety_stock(mean_d, std, lead, 2)),
                         "order_quantity": round(order_quantity(mean_d))})
        rows.sort(key=lambda r: -r["reorder_point"])
        return {"store": store, "lead_days": lead, "items": rows[:top]}
