.PHONY: setup data pipeline test lint typecheck api dashboard
setup:
	pip install -r requirements-dev.txt
data:
	python -m src.data.generate_synthetic --stores 5 --products 50
pipeline: data
	python -m src.pipeline
	python -m src.forecast
	python -m src.track
test:
	python -m pytest -q
lint:
	ruff check src app tests
typecheck:
	mypy src app
api:
	uvicorn app.api:app --port 8000
dashboard:
	streamlit run app/dashboard.py
