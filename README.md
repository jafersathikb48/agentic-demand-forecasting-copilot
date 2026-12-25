# Agentic Demand Forecasting Copilot

[![CI](https://img.shields.io/github/actions/workflow/status/jafersathikb48/agentic-demand-forecasting-copilot/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/jafersathikb48/agentic-demand-forecasting-copilot/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-forecasting-2E8B57?style=flat-square) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

Demand forecasting on real Walmart daily sales (M5), with prediction intervals, an inventory simulator built on the forecasts, and a tool-calling agent you can ask questions in plain English.

I built it to go through the whole forecasting workflow on real data instead of stopping at a model score: a checksummed download, features that can't leak the future, rolling-origin backtests, conformal intervals, hierarchical reconciliation, a price-reduction uplift estimate, an (s, Q) inventory simulation, a FastAPI service and a Streamlit dashboard.

The agent sits on top. Ask it something like *"What if lead time doubles for FOODS_3_090 at CA_1?"* and it calls the forecasting and inventory tools to answer. If an LLM answer contains a number that isn't in the tool outputs, the answer is rejected.

| Forecasts with intervals | Agent chat |
|---|---|
| <img src="docs/images/dashboard-forecasts.png" alt="Streamlit Forecasts tab showing a 28-day forecast with prediction intervals for FOODS_3_090 at CA_1"> | <img src="docs/images/dashboard-chat.png" alt="Streamlit Chat tab showing a forecast explanation and its tool outputs"> |

## Data

Daily unit sales of 10 Walmart stores in California, Texas and Wisconsin, from the [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) data. `make data` downloads the 48 MB archive from its [Zenodo mirror](https://doi.org/10.5281/zenodo.12636070) (CC BY 4.0), checks the SHA-256 and keeps:

- all 10 stores and the 15 best-selling items in each category (FOODS, HOBBIES, HOUSEHOLD), so 450 store-item series
- the last 1,095 days, 2013-05-24 to 2016-05-22: 491,204 rows and 5,849,622 units sold
- weekly prices, the M5 calendar of events and SNAP days, and the real calendar and prices for the 28 days after the last sale, which the forecast uses

M5 doesn't have promotion or stockout flags, and I didn't want to make them up. Instead, a `discount` flag marks days where the price is at least 5% below the highest price of the previous 56 days, and stockouts are listed as a limitation. Column details are in [docs/data_dictionary.md](docs/data_dictionary.md).

## What it does

The data is organised as state > store > category > item, with item launch dates taken from the first listed price. Every demand feature is shifted by at least the 28-day horizon, so nothing leaks.

- Seasonal naive, ETS, LightGBM (Tweedie and quantile objectives) and an optional Chronos adapter, all behind one interface
- 7 rolling-origin folds of 28 days, scored with WAPE, RMSE, bias and MASE
- Locally scaled split conformal intervals, plus q10/q90 quantile models
- Bottom-up and MinT reconciliation (shrunk covariance)
- Double machine learning on log sales for the price-reduction effect
- Safety stock, reorder point, order quantity and a Monte Carlo (s, Q) simulator with lost sales

The agent has five tools: forecast, model comparison, forecast explanation, policy simulation and reorder recommendations. With `ANTHROPIC_API_KEY` set it uses Anthropic tool calling. Without a key, a rule-based offline router picks the tool from keywords and ids in the question and answers from a template. If an LLM answer has ungrounded numbers, the guardrail throws it away and returns the offline router's answer instead.

It's served through FastAPI (`POST /ask`, `GET /health`) and a Streamlit dashboard, and pipeline results are logged to a local MLflow SQLite store.

Stack: Python 3.12, pandas, NumPy, PyArrow, scikit-learn, LightGBM, statsmodels, MLflow, FastAPI, Uvicorn, Pydantic, Streamlit, the Anthropic SDK (optional), pytest, Ruff, mypy, Docker and GitHub Actions.

## Results

These come from `reports/results.json`: the M5 subset above (450 series), 7 folds of 28 days, the last one ending 2016-05-22.

| Model | WAPE | RMSE | Bias | MASE |
|---|---|---|---|---|
| LightGBM | **0.4469** | 8.768 | -0.0517 | 0.816 |
| ETS | 0.4611 | 9.012 | -0.0004 | 0.827 |
| Seasonal naive | 0.4916 | 9.633 | 0.0053 | 0.874 |

LightGBM had the lowest error on every metric, but it under-forecast by about 5% overall. ETS was close to unbiased.

The 90% intervals covered 91.8% of actuals on the last fold (90.4% to 94.0% by category), so they're slightly too wide. Pinball loss was 0.963 for q10 and 1.476 for q90.

I couldn't measure cold start on this subset. 13 series launched after the start of the period, but all of them more than 90 days before the first fold.

The double-ML estimate for price reductions came out at -8.0% (95% CI -11.5% to -4.3%). Reduced-price days are only 1.3% of rows, and a negative sign for a discount points to confounding (for example markdowns on items whose demand was already dropping). So I wouldn't read it as the causal effect of a discount.

Reconciliation, WAPE on the last fold:

| Method | Total | Region and store | Bottom |
|---|---|---|---|
| Independent base | 0.043 | 0.079 | 0.409 |
| Bottom-up | 0.066 | 0.089 | 0.409 |
| MinT (shrunk) | 0.064 | 0.086 | 0.406 |

The independent ETS forecasts of the aggregates were the most accurate at those levels. Between the two coherent methods, MinT beat bottom-up at every level.

Inventory, 6-month simulation, mean per series:

| Policy | Stockout rate | Fill rate | Holding cost |
|---|---|---|---|
| Seasonal naive | 1.60% | 98.05% | 24,579 |
| LightGBM | 2.20% | 97.57% | 22,211 |

The LightGBM policy held about 10% less stock but ran out more often, which fits its negative bias. Neither policy is better on everything.

## How it works

```mermaid
flowchart LR
  D[M5 download and checksum] --> F[Features] --> M[Models and backtest]
  M --> U[Conformal intervals] --> I[Inventory simulation]
  M --> R[Reconciliation]
  U --> T[Agent tools] --> A[FastAPI /ask]
  T --> S[Streamlit]
  I --> T
```

```text
src/
  config.py            horizon, fold count and seed
  data/                M5 download, checksum and preparation
  features/            leakage-safe feature builder
  models/              forecasters, conformal intervals, reconciliation
  evaluation/          metrics and rolling-origin folds
  causal/              price-reduction uplift (double ML)
  inventory/           safety stock, reorder point, simulator
  agent/               tools, offline router, Anthropic adapter, guardrails
  pipeline.py          backtest, evaluation and reports/results.json
  forecast.py          28-day forecast written to reports/forecast.parquet
  track.py             MLflow logging
app/                   FastAPI service and Streamlit dashboard
tests/                 pytest suite, with a small real M5 sample in tests/data
notebooks/             exploratory analysis
docs/                  data dictionary and screenshots
```

A few trade-offs I made on purpose. Forecasting is direct at 28 days, so demand lags are at least 28 days old. That avoids leakage but ignores the most recent signal for short horizons. Using only best sellers keeps the daily series dense enough to forecast and the pipeline down to a few minutes, but leaves out intermittent items. Split conformal intervals are simple, with no guarantee under drift. And the agent can only call the five registered tools.

## Running it

```bash
git clone https://github.com/jafersathikb48/agentic-demand-forecasting-copilot.git
cd agentic-demand-forecasting-copilot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
make setup          # pip install -r requirements-dev.txt
```

`pip install -r requirements.txt` gives a runtime-only install. No `make`? Run the commands from the `Makefile` by hand.

To use a real LLM, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` (and optionally `ANTHROPIC_MODEL`, default `claude-sonnet-5-5`). Without a key the offline router is used. `.env` is gitignored.

```bash
make data        # download M5 (48 MB, checksum verified) and prepare data/
make pipeline    # data, then backtest, forecast and MLflow logging (about 6 minutes)
make dashboard   # Streamlit on http://localhost:8501
make api         # FastAPI on http://localhost:8000
```

`python -m src.data.m5 --help` shows the subset options (stores, items per category, days).

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What if lead time doubles for FOODS_3_090 at CA_1?"}'
```

Store ids look like `CA_1` and item ids like `FOODS_3_090`. Model comparisons also take a category (`FOODS`) or a state (`TX`).

`make pipeline` writes `data/sales.parquet`, `data/future.parquet`, `reports/results.json`, `reports/predictions.parquet` and `reports/forecast.parquet`. The API and dashboard need those files and tell you if they're missing.

For Docker, run `make pipeline` on the host first and then `docker compose up --build`. The API is on port 8000 and the dashboard on 8501, with `data/` and `reports/` mounted in. Both containers run as a non-root user.

Chronos is optional: `pip install chronos-forecasting torch`, then `make pipeline`. Without it the adapter is a labelled stub (seasonal naive) and stays out of the leaderboard.

## Tests

```bash
make test        # tests on the small sample in tests/data
make lint        # ruff check src app tests
make typecheck   # mypy src app
```

## Limitations

- Results cover the 450 best-selling series, not all 30,490 in M5. Slow-moving and intermittent items would score worse.
- There's no stockout flag in M5, so zero sales from a stockout count as zero demand, in training and in the simulator.
- There's no promotion flag either. The `discount` flag comes from price changes and can also catch permanent price cuts.
- Chronos is a stub in these results and isn't on the leaderboard.
- Reconciliation covers total, state, store and store-item, but not category.
- The simulator treats observed sales as demand, and holding cost is 1 per unit per day.
- Prices, events and SNAP days are treated as known in backtests and the forecast. M5 does provide them for the forecast period.
- The guardrail checks that numbers appear in tool outputs, not that they're used correctly.
- The numbers above are from `make pipeline` on the current code. Reruns on other platforms can differ in the last decimal places.
- I've tested the API and every dashboard tab with the offline router, and the API has automated tests. I haven't run the Docker setup or the Anthropic adapter end to end.

## Data licence

M5 data is from Walmart via the M5 Forecasting competition; Zenodo mirror [10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Zenodo record says it was taken over from Kaggle, so the competition rules may also apply. The sample in `tests/data` is a subset of the same data.

## License

[MIT](LICENSE). Made by [Jafer Sathik B](https://github.com/jafersathikb48).
