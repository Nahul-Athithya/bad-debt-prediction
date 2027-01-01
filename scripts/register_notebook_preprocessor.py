"""Attach the notebook-fitted preprocessor to the registered CatBoost model."""

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "experiment.ipynb"
MODEL_NAME = "bad-dept-catboost"
MODEL_ALIAS = "challenger"
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"


def main():
    tracking_uri = f"sqlite:///{(ROOT / 'notebooks' / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    current_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    classifier = mlflow.sklearn.load_model(MODEL_URI)

    # Re-run only the notebook's data cleaning and preprocessing cells.
    # Cell 61 writes to MySQL, so it is intentionally skipped.
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    context = {"pd": pd, "np": np}
    for name, value in {
        "ColumnTransformer": ColumnTransformer,
        "SimpleImputer": SimpleImputer,
        "train_test_split": train_test_split,
        "Pipeline": Pipeline,
        "LabelEncoder": LabelEncoder,
        "OneHotEncoder": OneHotEncoder,
        "StandardScaler": StandardScaler,
    }.items():
        context[name] = value

    for index in range(3, 83):
        if index == 61:
            continue
        cell = notebook["cells"][index]
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.strip():
            exec(compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"), context)

    preprocessor = context["preprocessor"]
    X_train = context["X_train"]
    transformed_train = context["X_train_transformed"]
    expected_features = getattr(classifier, "n_features_in_", None) or None
    if expected_features is None:
        signature = mlflow.models.get_model_info(MODEL_URI).signature
        input_spec = next(iter(signature.inputs), None) if signature else None
        if input_spec is not None and len(input_spec.shape) == 2:
            expected_features = input_spec.shape[1]
    if expected_features != transformed_train.shape[1]:
        raise RuntimeError(
            f"Notebook preprocessing produced {transformed_train.shape[1]} features, "
            f"but the registered model expects {expected_features}. The challenger alias was not changed."
        )

    with mlflow.start_run(run_name="Notebook CatBoost with matching preprocessor") as run:
        mlflow.set_tags({
            "source_registered_model": MODEL_NAME,
            "source_model_version": str(current_version.version),
            "notebook": str(NOTEBOOK.relative_to(ROOT)),
        })
        mlflow.sklearn.log_model(
            sk_model=classifier,
            name="model",
            input_example=transformed_train[:5],
            serialization_format="cloudpickle",
        )
        mlflow.sklearn.log_model(
            sk_model=preprocessor,
            name="preprocessor",
            input_example=X_train.iloc[:5],
            serialization_format="cloudpickle",
        )
        run_id = run.info.run_id

    new_version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=MODEL_NAME,
        await_registration_for=300,
    )
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, new_version.version)
    print(
        f"Registered the existing CatBoost model as version {new_version.version} "
        f"with its notebook preprocessor; alias @{MODEL_ALIAS} now points to it."
    )


if __name__ == "__main__":
    main()
