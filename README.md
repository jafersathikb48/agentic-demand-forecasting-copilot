# Agentic Demand Forecasting Copilot

Forecast retail demand with uncertainty, turn the forecasts into inventory decisions, and ask
questions through a tool-calling agent. The project runs end to end on a synthetic retail
dataset: data generation, leakage-safe features, rolling-origin backtesting, conformal
intervals, hierarchical reconciliation, promotion uplift, an inventory simulator, a FastAPI
service and a Streamlit dashboard.

## Features
- **Synthetic hierarchical data:** region > store > category > product, with trend, weekly and
  yearly seasonality, price elasticity, promotions, holidays, stockouts (censored sales) and
  late-launched products (cold start).
- **Leakage-safe features:** every demand feature is shifted by at least the 28-day horizon, and
  stockout days are not treated as true demand.
- **Forecasters behind one interface:** seasonal naive, ETS, LightGBM (Tweedie and quantile
  objectives) and an optional Chronos adapter.
- **Rolling-origin backtest:** 7 folds of 28 days, scored with WAPE, RMSE, bias and MASE.
- **Uncertainty:** locally scaled split conformal intervals plus q10/q90 quantile models.
- **Hierarchical reconciliation:** bottom-up and MinT with a shrunk covariance.
- **Promotion uplift:** double machine learning on log sales.
- **Inventory policy:** safety stock, reorder point, order quantity and a Monte Carlo
  (s, Q) simulator with lost sales.
- **Agent:** five tools (forecast, model comparison, forecast explanation, policy simulation,
  reorder recommendations). It uses an offline deterministic router by default, or Anthropic
  tool calling when `ANTHROPIC_API_KEY` is set. A guardrail rejects LLM answers that contain
  numbers absent from the tool outputs and falls back to the deterministic answer.
- **Interfaces:** FastAPI (`POST /ask`, `GET /health`) and a Streamlit dashboard.
- **Experiment tracking:** pipeline results are logged to a local MLflow SQLite store.

## Technology stack
Python 3.12, pandas, NumPy, PyArrow, scikit-learn, LightGBM, statsmodels, MLflow, FastAPI,
Uvicorn, Pydantic, Streamlit, the Anthropic SDK, pytest, Ruff, Docker and GitHub Actions.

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

## Installation
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
make setup          # pip install -r requirements-dev.txt
```
Use `pip install -r requirements.txt` for a runtime-only install. Without `make`, run the
commands from the `Makefile` directly.

## Configuration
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
`make pipeline` writes `data/sales.parquet`, `reports/results.json`,
`reports/predictions.parquet` and `reports/forecast.parquet`; the API and dashboard need these
files and report a clear error if they are missing.

Docker: run `make pipeline` on the host first, then `docker compose up --build`. The API is
served on port 8000 and the dashboard on port 8501, with `data/` and `reports/` mounted in.

Optional Chronos adapter: `pip install chronos-forecasting torch`, then `make pipeline`.
Without it the adapter is a labelled stub (seasonal naive) and is left out of the leaderboard.

## Results
Synthetic data: 5 stores, 50 products, 244,520 rows. 7 rolling-origin folds of 28 days.
Stockout days are excluded from scoring. Source: `reports/results.json`.

| Model | WAPE | RMSE | Bias | MASE |
|---|---|---|---|---|
| LightGBM (keeps censored rows) | 0.3567 | 5.190 | -0.029 | 0.646 |
| LightGBM (drops censored rows) | 0.3573 | 5.182 | -0.019 | 0.648 |
| ETS | 0.3918 | 5.744 | 0.007 | 0.703 |
| Seasonal naive | 0.4183 | 6.142 | -0.015 | 0.752 |

- **Censored demand:** dropping stockout rows reduced under-forecast bias (-0.029 to -0.019);
  WAPE was essentially unchanged.
- **Intervals:** 90% target, 86.8% empirical on the last fold (84.9% to 89.6% by category),
  so they under-cover.
- **Quantile pinball loss:** q10 0.678, q90 0.934.
- **Cold start** (under 90 days of history): WAPE 0.346.
- **Promotion uplift (double ML):** 46.2% (95% CI 45.1% to 47.3%). Total effect including the
  discount; assumes no unobserved confounding.

| Reconciliation WAPE (last fold) | Total | Region and store | Bottom |
|---|---|---|---|
| Independent base | 0.204 | 0.216 | 0.353 |
| Bottom-up | 0.053 | 0.071 | 0.353 |
| MinT (shrunk) | 0.098 | 0.110 | 0.374 |

Bottom-up beat MinT here: the aggregate ETS base forecasts were much weaker than summed
LightGBM forecasts.

| 6-month inventory simulation (mean per series) | Stockout rate | Fill rate | Holding cost |
|---|---|---|---|
| Seasonal-naive policy | 0.79% | 99.22% | 20,039 |
| LightGBM policy | 0.51% | 99.61% | 19,634 |

## Design decisions and trade-offs
- Direct 28-day forecasting: demand lags are at least 28 days old, which avoids leakage but
  ignores the latest signal at short horizons.
- Locally scaled split conformal intervals: simple, but no guarantee under drift.
- The agent falls back to a deterministic answer if an LLM states an ungrounded number, and only
  the five registered tools can be called.

## Limitations
- Synthetic data only; results will not transfer to real retailers as they are.
- Chronos is a **stub** in these results and is not in the leaderboard.
- Hierarchy reconciliation covers total, region, store and store-product (not category).
- The simulator treats observed (censored) sales as demand; holding cost is 1 per unit per day.
- Price and promotions are assumed known in backtests.
- The guardrail checks that numbers exist in tool outputs, not that they are used correctly.
- The figures above come from an earlier pipeline run recorded in `reports/results.json` and
  have not been regenerated since the latest code changes.
- The Streamlit dashboard, FastAPI service, Docker setup, CI workflow and real LLM adapter have
  not been tested.

## License
MIT. See `LICENSE`.
