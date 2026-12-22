"""Run everything and write real results to reports/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.causal.uplift import promo_uplift
from src.config import N_FOLDS
from src.evaluation.backtest import rolling_folds
from src.evaluation.metrics import bias, pinball, rmse, wape
from src.features.build import KEYS, build_features
from src.inventory.policy import simulate
from src.models.forecasters import (
    ETS,
    ChronosAdapter,
    Forecaster,
    LightGBM,
    SeasonalNaive,
    ets_series,
)
from src.models.reconcile import bottom_up, mint, summing_matrix
from src.models.uncertainty import conformal_radius, interval


def mase_mean(train: pd.DataFrame, preds: pd.DataFrame, col: str) -> float:
    scales = train.groupby(KEYS)["sales"].apply(lambda s: s.diff(7).abs().mean())
    errors = (preds["sales"] - preds[col]).abs().groupby([preds[k] for k in KEYS]).mean()
    return float((errors / scales.reindex(errors.index).clip(lower=1e-9)).mean())


def backtest(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    chronos = ChronosAdapter()
    models: dict[str, Forecaster] = {
        "seasonal_naive": SeasonalNaive(), "ets": ETS(), "lightgbm": LightGBM(),
        "lgbm_keep_censored": LightGBM(drop_censored=False),
        "q10": LightGBM(0.1), "q90": LightGBM(0.9)}
    if not chronos.is_stub:
        models["chronos"] = chronos
    out, rows = [], []
    for fold, (train, test) in enumerate(rolling_folds(df, N_FOLDS)):
        print("fold", fold + 1, "/", N_FOLDS, flush=True)
        res = test[["date", "region", "store", "category", "product", "sales", "stockout"]].copy()
        res["fold"] = fold
        first = train.groupby(KEYS)["date"].min()
        age = (train["date"].max() - first).dt.days
        idx = pd.MultiIndex.from_frame(res[KEYS])
        res["cold"] = ~(age.reindex(idx).to_numpy() >= 90)
        for name, model in models.items():
            res[name] = model.predict(train, test)
        clean = res[res["stockout"] == 0]
        for name in models:
            if name.startswith("q"):
                continue
            rows.append({"model": name, "fold": fold, "wape": wape(clean["sales"], clean[name]),
                         "rmse": rmse(clean["sales"], clean[name]),
                         "bias": bias(clean["sales"], clean[name]),
                         "mase": mase_mean(train, clean, name)})
        out.append(res)
    return pd.concat(out), pd.DataFrame(rows), chronos.is_stub


def reconciliation(df: pd.DataFrame, preds: pd.DataFrame) -> dict[str, float]:
    bottom = df[["region", "store", "product"]].drop_duplicates().sort_values(["store", "product"])
    S = summing_matrix(bottom)
    n_agg = len(S) - len(bottom)
    wide = df.pivot_table(index="date", columns=KEYS, values="sales", fill_value=0)
    actual = S @ wide.to_numpy().T
    bottom_f = (preds.pivot_table(index="date", columns=KEYS, values="lightgbm", fill_value=0)
                .reindex(columns=wide.columns, fill_value=0))
    base, truth = [], []
    for fold in range(N_FOLDS):
        dates = preds.loc[preds["fold"] == fold, "date"].drop_duplicates().sort_values()
        start = wide.index.get_loc(dates.iloc[0])
        agg = np.array([ets_series(actual[i, :start], len(dates)) for i in range(n_agg)])
        base.append(np.vstack([agg, bottom_f.loc[dates].to_numpy().T]))
        truth.append(actual[:, start:start + len(dates)])
    resid = np.hstack(truth[:-1]) - np.hstack(base[:-1])
    y, f = truth[-1], base[-1]
    results = {"base": f, "bottom_up": bottom_up(S, f), "mint": mint(S, f, resid)}
    levels = {"total": slice(0, 1), "region_store": slice(1, n_agg), "bottom": slice(n_agg, None)}
    return {f"{m}_{lv}_wape": wape(y[s], r[s]) for m, r in results.items()
            for lv, s in levels.items()}


def main() -> None:
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    df = build_features(pd.read_parquet("data/sales.parquet"))
    preds, metrics, stub = backtest(df)
    board = metrics.drop(columns="fold").groupby("model").mean().sort_values("wape")

    last = preds["fold"] == N_FOLDS - 1
    calib = preds[~last & (preds["stockout"] == 0)]
    radius = conformal_radius(calib["sales"].to_numpy(), calib["lightgbm"].to_numpy())
    preds["lower"], preds["upper"] = interval(preds["lightgbm"].to_numpy(), radius)
    hold = preds[last & (preds["stockout"] == 0)]
    covered = hold["sales"].between(hold["lower"], hold["upper"])
    clean = preds[preds["stockout"] == 0]
    cold = clean[clean["cold"]]

    sims = []
    for _, g in preds.groupby(KEYS):
        g = g.sort_values("date")
        if len(g) < 196:  # 14 days to estimate error + 182 days (6 months) simulated
            continue
        warm, window = g.iloc[:-182], g.tail(182)
        for policy in ("seasonal_naive", "lightgbm"):
            std = float((warm["sales"] - warm[policy]).std())
            sims.append({"policy": policy, **simulate(
                window["sales"].to_numpy(float), window[policy].to_numpy(float), std, runs=20)})
    inventory = pd.DataFrame(sims).groupby("policy").mean()

    summary = {
        "rows": len(df), "stores": df["store"].nunique(), "products": df["product"].nunique(),
        "chronos_is_stub": stub,
        "leaderboard": board.round(4).to_dict("index"),
        "pinball_q10": pinball(clean["sales"], clean["q10"], 0.1),
        "pinball_q90": pinball(clean["sales"], clean["q90"], 0.9),
        "conformal_90_coverage": float(covered.mean()),
        "coverage_by_category": covered.groupby(hold["category"]).mean().round(4).to_dict(),
        "cold_start_wape": wape(cold["sales"], cold["lightgbm"]) if len(cold) else None,
        "reconciliation": reconciliation(df, preds),
        "promo_uplift": promo_uplift(df),
        "inventory": inventory.round(4).to_dict("index"),
    }
    (reports / "results.json").write_text(json.dumps(summary, indent=2))
    preds.to_parquet(reports / "predictions.parquet", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
