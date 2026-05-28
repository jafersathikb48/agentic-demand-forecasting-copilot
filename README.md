# Agentic Demand Forecasting Copilot

Forecast retail demand with uncertainty, turn the forecasts into inventory decisions, and ask
questions through a tool-calling agent. Everything runs on a synthetic retail dataset.

## Quick start
```bash
make setup
make pipeline
make test
make dashboard   # http://localhost:8501
make api         # POST /ask {"question": "What if lead time doubles for P001 at S00?"}
```

## License
MIT. See `LICENSE`.
