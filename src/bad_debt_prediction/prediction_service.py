"""Stateless inference service for the approved feature-set model."""

import json
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class PredictionService:
    """Load one bundled sklearn pipeline and validate single-row requests."""

    def __init__(self, project_root: Path | None = None):
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.version = os.getenv("BAD_DEBT_FEATURE_VERSION", "v3").lower()
        self.model_path = Path(os.getenv(
            "BAD_DEBT_MODEL_PATH", "/models/catboost_v3.joblib"
        ))
        self._model = None
        self._schema = None

    @property
    def schema(self) -> dict:
        if self._schema is None:
            if self.version not in {"v1", "v2", "v3"}:
                raise ValueError("BAD_DEBT_FEATURE_VERSION must be v1, v2, or v3.")
            path = self.project_root / "data" / "versions" / self.version / "schema.json"
            if not path.is_file():
                raise FileNotFoundError(f"Feature schema not found: {path}")
            self._schema = json.loads(path.read_text(encoding="utf-8"))
        return self._schema

    @property
    def model(self):
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Approved model artifact is missing at {self.model_path}. "
                    "Export the approved MLflow run and mount the artifact here."
                )
            self._model = joblib.load(self.model_path)
        return self._model

    def public_schema(self) -> dict:
        return {
            "version": self.version,
            "features": [
                {"name": name, "numeric": dtype != "str"}
                for name, dtype in self.schema["dtypes"].items()
                if name != self.schema["target_column"]
            ],
        }

    def predict(self, values: dict) -> dict:
        expected = self.schema["feature_columns"]
        missing = [column for column in expected if column not in values]
        unexpected = [column for column in values if column not in expected]
        if missing or unexpected:
            raise ValueError(f"Input fields mismatch; missing={missing}, unexpected={unexpected}.")

        row = {}
        for column in expected:
            dtype = self.schema["dtypes"].get(column, "str")
            value = values[column]
            if value is None:
                row[column] = np.nan
            elif dtype == "str":
                if not isinstance(value, str):
                    raise ValueError(f"{column} must be text or null.")
                row[column] = value
            else:
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{column} must be numeric or null.") from exc
                if not math.isfinite(number):
                    raise ValueError(f"{column} must be finite or null.")
                row[column] = int(number) if dtype.startswith("int") else number

        model = self.model
        frame = pd.DataFrame([row], columns=expected)
        prediction = int(model.predict(frame)[0])
        classes = [int(label) for label in model.classes_]
        labels = sorted(self.schema["target_counts"])
        if prediction < 0 or prediction >= len(labels):
            raise ValueError("Model returned a class not represented in the schema.")
        probability_matrix = model.predict_proba(frame)
        bad_class_index = classes.index(labels.index("Bad"))
        return {
            "predicted_label": labels[prediction],
            "bad_probability": float(probability_matrix[0, bad_class_index]),
            "model_version": self.version,
        }
