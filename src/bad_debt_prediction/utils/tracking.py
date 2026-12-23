import json
import hashlib
import math
from numbers import Real
import re
from pathlib import Path


def configure_mlflow(project_root: Path, settings: dict | None = None):
    """Set up an MLflow experiment; use a local store unless configured otherwise."""
    settings = settings or {}
    if not settings.get("enabled", True):
        return None
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError(
            "MLflow tracking is enabled but MLflow is not installed. "
            "Install the project tracking extra with `pip install -e '.[tracking]'`."
        ) from error

    tracking_uri = settings.get("tracking_uri")
    artifact_uri = settings.get("artifact_uri")
    if not tracking_uri:
        database_path = (project_root / settings.get("database", "mlflow.db")).resolve()
        tracking_uri = f"sqlite:///{database_path.as_posix()}"
    if not artifact_uri:
        artifact_uri = (project_root / settings.get("artifact_store", "mlartifacts")).resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = settings.get("experiment_name", "bad-debt-prediction")
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_uri,
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return mlflow


def safe_params(values: dict) -> dict:
    """Convert estimator parameters into MLflow-compatible scalar strings."""
    result = {}
    for key, value in values.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            rendered = str(value)
        else:
            rendered = json.dumps(value, sort_keys=True, default=str)
        result[str(key)[:250]] = rendered[:480]
    return result


def metric_key(value: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip()).strip("_").lower()
    return key[:250] or "metric"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_metrics(values: dict, prefix: str = "") -> dict:
    metrics = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            continue
        number = float(value)
        if math.isfinite(number):
            metrics[f"{prefix}{metric_key(str(key))}"] = number
    return metrics


def log_model_run(
    mlflow,
    run_name: str,
    model,
    params: dict,
    metrics: dict,
    tags: dict,
    artifacts: list[Path] | None = None,
    serialization_format: str = "cloudpickle",
) -> str:
    """Log one evaluated sklearn-compatible model and its metadata."""
    if mlflow is None:
        return ""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(safe_params(params))
        mlflow.log_metrics(numeric_metrics(metrics))
        mlflow.set_tags({key: str(value) for key, value in tags.items() if value is not None})
        if artifacts:
            for artifact in artifacts:
                artifact = Path(artifact)
                if artifact.is_file():
                    mlflow.log_artifact(str(artifact), artifact_path="run_metadata")
        if model is not None:
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                serialization_format=serialization_format,
            )
        return run.info.run_id


def log_tracking_summary(mlflow, run_name: str, params: dict, metrics: dict,
                         tags: dict, artifacts: list[Path] | None = None) -> str:
    return log_model_run(
        mlflow=mlflow, run_name=run_name, model=None, params=params,
        metrics=metrics, tags=tags, artifacts=artifacts,
    )
