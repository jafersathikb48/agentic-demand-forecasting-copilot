<div align="center">

# Agentic Demand Forecasting Copilot

**Forecast retail demand with uncertainty, turn forecasts into inventory decisions, and ask questions through a tool-calling agent, end to end on a synthetic retail dataset.**

[![CI](https://img.shields.io/github/actions/workflow/status/jafersathikb48/agentic-demand-forecasting-copilot/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/jafersathikb48/agentic-demand-forecasting-copilot/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-forecasting-2E8B57?style=flat-square) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[Overview](#overview) · [Features](#features) · [Results](#results) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Limitations](#limitations)

</div>

---

## Overview

The project covers the full forecasting workflow: synthetic data generation, leakage-safe features, rolling-origin backtesting, conformal prediction intervals, hierarchical reconciliation, promotion uplift, an inventory simulator, a FastAPI service and a Streamlit dashboard.

A tool-calling agent sits on top. It answers questions such as *"What if lead time doubles for P001 at S00?"* by calling forecasting and inventory tools, and it rejects LLM answers that contain numbers absent from the tool outputs.

## Features

| Area | Capability |
|---|---|
| **Data** | Synthetic hierarchy (region > store > category > product) with trend, weekly and yearly seasonality, price elasticity, promotions, holidays, stockouts (censored sales) and late-launched products (cold start). |
| **Features** | Leakage-safe: every demand feature is shifted by at least the 28-day horizon, and stockout days are not treated as true demand. |
| **Forecasters** | One interface for seasonal naive, ETS, LightGBM (Tweedie and quantile objectives) and an optional Chronos adapter. |
| **Backtesting** | Rolling-origin evaluation: 7 folds of 28 days, scored with WAPE, RMSE, bias and MASE. |
| **Uncertainty** | Locally scaled split conformal intervals plus q10/q90 quantile models. |
| **Reconciliation** | Bottom-up and MinT with a shrunk covariance. |
| **Promotion uplift** | Double machine learning on log sales. |
| **Inventory** | Safety stock, reorder point, order quantity and a Monte Carlo (s, Q) simulator with lost sales. |
| **Agent** | Five tools (forecast, model comparison, forecast explanation, policy simulation, reorder recommendations). Uses an offline deterministic router by default, or Anthropic tool calling when `ANTHROPIC_API_KEY` is set. A guardrail rejects answers with ungrounded numbers and falls back to the deterministic answer. |
| **Interfaces** | FastAPI (`POST /ask`, `GET /health`) and a Streamlit dashboard. |
| **Tracking** | Pipeline results are logged to a local MLflow SQLite store. |

<!--
SCREENSHOTS: add your own images to docs/images/, then remove the comment markers
around this block. The dashboard has five tabs (Forecasts, Leaderboard, Hierarchy,
Inventory, Chat); capture it after running `make pipeline` and `make dashboard`.

## Screenshots

| Forecasts with intervals | Model leaderboard |
|---|---|
| <img src="docs/images/dashboard-forecasts.png" alt="Streamlit Forecasts tab showing a 28-day forecast with prediction intervals"> | <img src="docs/images/dashboard-leaderboard.png" alt="Streamlit Leaderboard tab comparing forecasting models"> |

| Inventory simulation | Agent chat |
|---|---|
| <img src="docs/images/dashboard-inventory.png" alt="Streamlit Inventory tab"> | <img src="docs/images/dashboard-chat.png" alt="Streamlit Chat tab answering a what-if question"> |
-->

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data and modelling | pandas, NumPy, PyArrow, scikit-learn, LightGBM, statsmodels |
| Experiment tracking | MLflow |
| Services and UI | FastAPI, Uvicorn, Pydantic, Streamlit |
| Agent | Anthropic SDK (optional), offline deterministic router |
| Quality and delivery | pytest, Ruff, Docker, GitHub Actions |

## Results

> Synthetic data: 5 stores, 50 products, 244,520 rows. 7 rolling-origin folds of 28 days. Stockout days are excluded from scoring. Source: `reports/results.json`.

### Forecast accuracy

| Model | WAPE | RMSE | Bias | MASE |
|---|---|---|---|---|
| LightGBM (keeps censored rows) | **0.3567** | 5.190 | -0.029 | 0.646 |
| LightGBM (drops censored rows) | 0.3573 | 5.182 | -0.019 | 0.648 |
| ETS | 0.3918 | 5.744 | 0.007 | 0.703 |
| Seasonal naive | 0.4183 | 6.142 | -0.015 | 0.752 |

### Key findings

- **Censored demand:** dropping stockout rows reduced under-forecast bias (-0.029 to -0.019); WAPE was essentially unchanged.
- **Intervals:** 90% target, 86.8% empirical on the last fold (84.9% to 89.6% by category), so they under-cover.
- **Quantile pinball loss:** q10 0.678, q90 0.934.
- **Cold start** (under 90 days of history): WAPE 0.346.
- **Promotion uplift (double ML):** 46.2% (95% CI 45.1% to 47.3%). This is the total effect including the discount and assumes no unobserved confounding.

### Hierarchical reconciliation

| Reconciliation WAPE (last fold) | Total | Region and store | Bottom |
|---|---|---|---|
| Independent base | 0.204 | 0.216 | 0.353 |
| Bottom-up | 0.053 | 0.071 | 0.353 |
| MinT (shrunk) | 0.098 | 0.110 | 0.374 |

Bottom-up beat MinT here: the aggregate ETS base forecasts were much weaker than summed LightGBM forecasts.

### Inventory simulation

| 6-month simulation (mean per series) | Stockout rate | Fill rate | Holding cost |
|---|---|---|---|
| Seasonal-naive policy | 0.79% | 99.22% | 20,039 |
| LightGBM policy | 0.51% | 99.61% | 19,634 |

## Architecture

```mermaid
flowchart LR
  D[Synthetic sales] --> F[Features] --> M[Models and backtest]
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
  data/                synthetic data generator
  features/            leakage-safe feature builder
  models/              forecasters, conformal intervals, reconciliation
  evaluation/          metrics and rolling-origin folds
  causal/              promotion uplift (double ML)
  inventory/           safety stock, reorder point, simulator
  agent/               tools, offline router, Anthropic adapter, guardrails
  pipeline.py          backtest, evaluation and reports/results.json
  forecast.py          28-day forecast written to reports/forecast.parquet
  track.py             MLflow logging
app/                   FastAPI service and Streamlit dashboard
tests/                 pytest suite
notebooks/             exploratory analysis
docs/                  data dictionary
```

### Design decisions and trade-offs

- **Direct 28-day forecasting:** demand lags are at least 28 days old, which avoids leakage but ignores the latest signal at short horizons.
- **Locally scaled split conformal intervals:** simple, but no guarantee under drift.
- **Grounded agent:** it falls back to a deterministic answer if an LLM states an ungrounded number, and only the five registered tools can be called.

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
make pipeline    # generate data, backtest, forecast, log to MLflow
make test        # run the test suite
make lint        # ruff check src app tests
make dashboard   # Streamlit on http://localhost:8501
make api         # FastAPI on http://localhost:8000
```

Query the API:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What if lead time doubles for P001 at S00?"}'
```

`make pipeline` writes `data/sales.parquet`, `reports/results.json`, `reports/predictions.parquet` and `reports/forecast.parquet`. The API and dashboard need these files and report a clear error if they are missing.

### Docker

Run `make pipeline` on the host first, then `docker compose up --build`. The API is served on port 8000 and the dashboard on port 8501, with `data/` and `reports/` mounted in.

### Optional: Chronos adapter

`pip install chronos-forecasting torch`, then `make pipeline`. Without it the adapter is a labelled stub (seasonal naive) and is left out of the leaderboard.

## Limitations

- Synthetic data only; results will not transfer to real retailers as they are.
- Chronos is a **stub** in these results and is not in the leaderboard.
- Hierarchy reconciliation covers total, region, store and store-product (not category).
- The simulator treats observed (censored) sales as demand; holding cost is 1 per unit per day.
- Price and promotions are assumed known in backtests.
- The guardrail checks that numbers exist in tool outputs, not that they are used correctly.
- The figures above come from an earlier pipeline run recorded in `reports/results.json` and have not been regenerated since the latest code changes.
- The Streamlit dashboard, FastAPI service, Docker setup and real LLM adapter have not been tested.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikb48](https://github.com/jafersathikb48)
