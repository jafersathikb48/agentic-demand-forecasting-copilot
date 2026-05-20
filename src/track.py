"""Log the pipeline results to MLflow."""
import json
from pathlib import Path

import mlflow

from src.config import HORIZON, N_FOLDS


def main() -> None:
    results = json.loads(Path("reports/results.json").read_text())
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("demand-forecasting")
    for name, metrics in results["leaderboard"].items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "folds": N_FOLDS, "horizon": HORIZON,
                               "stores": results["stores"], "products": results["products"]})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact("reports/results.json")
    print("logged", len(results["leaderboard"]), "runs")


if __name__ == "__main__":
    main()
