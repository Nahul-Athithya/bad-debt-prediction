"""Export the latest approved V3 CatBoost MLflow artifact for inference."""

import json
from pathlib import Path
import platform

import mlflow
import numpy
import pandas
import sklearn
import catboost
import yaml
from mlflow import MlflowClient

from bad_debt_prediction.services.model_service import get_project_root


def main() -> Path:
    root = get_project_root()
    config = yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))
    tracking = config.get("tracking", {})
    database = (root / tracking.get("database", "mlflow.db")).resolve()
    uri = tracking.get("tracking_uri", f"sqlite:///{database.as_posix()}")
    mlflow.set_tracking_uri(uri)
    experiment = MlflowClient().get_experiment_by_name(
        tracking.get("experiment_name", "bad-debt-prediction")
    )
    if experiment is None:
        raise RuntimeError("The configured MLflow experiment does not exist.")
    runs = MlflowClient().search_runs(
        [experiment.experiment_id],
        filter_string=(
            "tags.dataset_version = 'v3' AND tags.model_name = 'CatBoost' "
            "AND params.model_artifact_logged = 'True'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("No logged V3 CatBoost model artifact was found in MLflow.")
    run = runs[0]
    model = mlflow.sklearn.load_model(f"runs:/{run.info.run_id}/model")
    output_dir = root / "artifacts" / "deployment"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "catboost_v3.joblib"
    import joblib

    joblib.dump(model, model_path, compress=3)
    manifest = {
        "dataset_version": "v3",
        "model_name": "CatBoost",
        "mlflow_run_id": run.info.run_id,
        "dataset_sha256": run.data.tags.get("dataset_sha256"),
        "validation_selection_metric": "PR-AUC (Bad)",
        "model_path": model_path.name,
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__,
            "catboost": catboost.__version__,
        },
    }
    (output_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Exported approved V3 CatBoost model from run {run.info.run_id} to {model_path}")
    return model_path


if __name__ == "__main__":
    main()
