<div align="center">

# Agentic Demand Forecasting Copilot

**Forecast retail demand with uncertainty, turn forecasts into inventory decisions, and ask questions through a tool-calling agent, end to end on real Walmart daily sales (M5).**

[![CI](https://img.shields.io/github/actions/workflow/status/jafersathikb48/agentic-demand-forecasting-copilot/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/jafersathikb48/agentic-demand-forecasting-copilot/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-forecasting-2E8B57?style=flat-square) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[Overview](#overview) · [Data](#data) · [Features](#features) · [Results](#results) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Limitations](#limitations)

</div>

---

## Overview

The project covers the full forecasting workflow on real retail data: a scripted download of the M5 Walmart sales data with a checksum, leakage-safe features, rolling-origin backtesting, conformal prediction intervals, hierarchical reconciliation, a price-reduction uplift estimate, an inventory simulator, a FastAPI service and a Streamlit dashboard.

A tool-calling agent sits on top. It answers questions such as *"What if lead time doubles for FOODS_3_090 at CA_1?"* by calling forecasting and inventory tools, and it rejects LLM answers that contain numbers absent from the tool outputs.

## Data

Real daily unit sales of 10 Walmart stores in California, Texas and Wisconsin, from the [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) data. `make data` downloads the archive (48 MB) from its [Zenodo mirror](https://doi.org/10.5281/zenodo.12636070) (CC BY 4.0), verifies its SHA-256 checksum and keeps:

- all 10 stores and the 15 best-selling items of each category (FOODS, HOBBIES, HOUSEHOLD): 450 store-item series;
- the last 1,095 days, 2013-05-24 to 2016-05-22: 491,204 rows and 5,849,622 units sold;
- weekly listed prices, the M5 calendar of events and SNAP days, and the real calendar and prices of the 28 days after the last sale, which the forecast uses.

M5 has no promotion or stockout flags. Instead of inventing them, a `discount` flag marks days when the price is at least 5% below the highest price of the previous 56 days, and stockouts are listed as a limitation. Column details are in [docs/data_dictionary.md](docs/data_dictionary.md).

## Features

| Area | Capability |
|---|---|
| **Data** | Real store > item daily sales with a state > store > category > item hierarchy, weekly prices, a derived price-reduction flag, calendar events, SNAP days and item launch dates (from the first listed price). |
| **Features** | Leakage-safe: every demand feature is shifted by at least the 28-day horizon. |
| **Forecasters** | One interface for seasonal naive, ETS, LightGBM (Tweedie and quantile objectives) and an optional Chronos adapter. |
| **Backtesting** | Rolling-origin evaluation: 7 folds of 28 days, scored with WAPE, RMSE, bias and MASE. |
| **Uncertainty** | Locally scaled split conformal intervals plus q10/q90 quantile models. |
| **Reconciliation** | Bottom-up and MinT with a shrunk covariance. |
| **Price-reduction uplift** | Double machine learning on log sales. |
| **Inventory** | Safety stock, reorder point, order quantity and a Monte Carlo (s, Q) simulator with lost sales. |
| **Agent** | Five tools (forecast, model comparison, forecast explanation, policy simulation, reorder recommendations). Uses Anthropic tool calling when `ANTHROPIC_API_KEY` is set; without a key, a rule-based offline router picks the tool from keywords and ids in the question and answers from a template. A guardrail rejects LLM answers with ungrounded numbers and falls back to the offline router's answer. |
| **Interfaces** | FastAPI (`POST /ask`, `GET /health`) and a Streamlit dashboard. |
| **Tracking** | Pipeline results are logged to a local MLflow SQLite store. |

## Screenshots

| Forecasts with intervals | Agent chat |
|---|---|
| <img src="docs/images/dashboard-forecasts.png" alt="Streamlit Forecasts tab showing a 28-day forecast with prediction intervals for FOODS_3_090 at CA_1"> | <img src="docs/images/dashboard-chat.png" alt="Streamlit Chat tab showing a forecast explanation and its tool outputs"> |

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data and modelling | pandas, NumPy, PyArrow, scikit-learn, LightGBM, statsmodels |
| Experiment tracking | MLflow |
| Services and UI | FastAPI, Uvicorn, Pydantic, Streamlit |
| Agent | Anthropic SDK (optional), rule-based offline router |
| Quality and delivery | pytest, Ruff, mypy, Docker, GitHub Actions |

## Results

> M5 subset: 10 stores, 45 items, 450 series, 491,204 rows (2013-05-24 to 2016-05-22). 7 rolling-origin folds of 28 days, the last ending on 2016-05-22. Source: `reports/results.json`.

### Forecast accuracy

| Model | WAPE | RMSE | Bias | MASE |
|---|---|---|---|---|
| LightGBM | **0.4469** | 8.768 | -0.0517 | 0.816 |
| ETS | 0.4611 | 9.012 | -0.0004 | 0.827 |
| Seasonal naive | 0.4916 | 9.633 | 0.0053 | 0.874 |

### Key findings

- **LightGBM** had the lowest error on every metric but under-forecast by about 5% overall; ETS was close to unbiased.
- **Intervals:** 90% target, 91.8% empirical on the last fold (90.4% to 94.0% by category), so they over-cover slightly.
- **Quantile pinball loss:** q10 0.963, q90 1.476.
- **Cold start:** 13 series launched after the start of the period, but all more than 90 days before the first fold, so no cold-start score could be measured on this subset.
- **Price-reduction uplift (double ML):** -8.0% (95% CI -11.5% to -4.3%). Reduced-price days are only 1.3% of rows, and the negative sign suggests the estimate is confounded (for example by markdowns on items whose demand was already falling), so it should not be read as the causal effect of a discount.

### Hierarchical reconciliation

| Reconciliation WAPE (last fold) | Total | Region and store | Bottom |
|---|---|---|---|
| Independent base | 0.043 | 0.079 | 0.409 |
| Bottom-up | 0.066 | 0.089 | 0.409 |
| MinT (shrunk) | 0.064 | 0.086 | 0.406 |

The independent ETS forecasts of the aggregates were the most accurate at those levels. Among the coherent methods, MinT beat bottom-up at every level.

### Inventory simulation

| 6-month simulation (mean per series) | Stockout rate | Fill rate | Holding cost |
|---|---|---|---|
| Seasonal-naive policy | 1.60% | 98.05% | 24,579 |
| LightGBM policy | 2.20% | 97.57% | 22,211 |

The LightGBM policy held about 10% less stock but stocked out more often, consistent with its negative bias; neither policy dominates.

## Architecture

```mermaid
flowchart LR
  D[M5 download and checksum] --> F[Features] --> M[Models and backtest]
  M --> U[Conformal intervals] --> I[Inventory simulation]
  M --> R[Reconciliation]
  U --> T[Agent tools] --> A[FastAPI /ask]
  T --> S[Streamlit]
  I --> T
```

### Project Structure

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

### Design decisions and trade-offs

- **Direct 28-day forecasting:** demand lags are at least 28 days old, which avoids leakage but ignores the latest signal at short horizons.
- **Best-selling items only:** keeps daily series dense enough to forecast and the pipeline to a few minutes, at the cost of excluding intermittent items.
- **Locally scaled split conformal intervals:** simple, but no guarantee under drift.
- **Grounded agent:** it falls back to the rule-based offline answer if an LLM states an ungrounded number, and only the five registered tools can be called.

## Getting Started

### Installation

```bash
git clone https://github.com/jafersathikb48/agentic-demand-forecasting-copilot.git
cd agentic-demand-forecasting-copilot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
make setup          # pip install -r requirements-dev.txt
```

Use `pip install -r requirements.txt` for a runtime-only install. Without `make`, run the commands from the `Makefile` directly.

### Configuration

Copy `.env.example` to `.env` to use a real LLM; without a key the offline router is used.

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Enables the Anthropic tool-calling agent when set |
| `ANTHROPIC_MODEL` | Model name (defaults to `claude-sonnet-5-5`) |

Never commit `.env`; it is listed in `.gitignore`.

## Usage

```bash
make data        # download M5 (48 MB, checksum verified) and prepare data/
make pipeline    # data, then backtest, forecast and MLflow logging (about 6 minutes)
make test        # run the test suite (uses the small sample in tests/data)
make lint        # ruff check src app tests
make typecheck   # mypy src app
make dashboard   # Streamlit on http://localhost:8501
make api         # FastAPI on http://localhost:8000
```

`python -m src.data.m5 --help` lists the subset options (stores, items per category, days).

Query the API:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What if lead time doubles for FOODS_3_090 at CA_1?"}'
```

Store ids look like `CA_1`, item ids like `FOODS_3_090`; model comparisons also accept a category (`FOODS`) or a state (`TX`).

`make pipeline` writes `data/sales.parquet`, `data/future.parquet`, `reports/results.json`, `reports/predictions.parquet` and `reports/forecast.parquet`. The API and dashboard need these files and report a clear error if they are missing.

### Docker

Run `make pipeline` on the host first, then `docker compose up --build`. The API is served on port 8000 and the dashboard on port 8501, with `data/` and `reports/` mounted in. Both containers run as a non-root user.

### Optional: Chronos adapter

`pip install chronos-forecasting torch`, then `make pipeline`. Without it the adapter is a labelled stub (seasonal naive) and is left out of the leaderboard.

## Limitations

- The results cover the 450 best-selling store-item series, not the full M5 data of 30,490 series; slow-moving and intermittent items would score worse.
- M5 has no stockout flag, so zero sales caused by stockouts are treated as zero demand, in training and in the simulator.
- M5 has no promotion flag; the `discount` flag is derived from price changes and can also mark permanent price cuts.
- Chronos is a **stub** in these results and is not in the leaderboard.
- Hierarchy reconciliation covers total, state, store and store-item (not category).
- The simulator treats observed sales as demand; holding cost is 1 per unit per day.
- Prices, events and SNAP days are taken as known in backtests and in the forecast; M5 provides them for the forecast period.
- The guardrail checks that numbers exist in tool outputs, not that they are used correctly.
- The figures above come from `make pipeline` on the current code and are recorded in `reports/results.json`. Reruns on other platforms can differ in the last decimal places.
- The FastAPI service and all dashboard tabs have been checked with the offline router, and the API has automated tests. The Docker setup and the Anthropic adapter have not been run end to end.

## Data licence

M5 data: Walmart, via the M5 Forecasting competition; Zenodo mirror [10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Zenodo record states it was taken over from Kaggle, so the competition's own rules may also apply. The small sample in `tests/data` is a subset of this data.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikb48](https://github.com/jafersathikb48)
