"""FastAPI endpoints for notebook-registered bad-debt model inference."""

import configparser
from functools import lru_cache
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from importlib.resources import files


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "bad-dept-catboost"
MODEL_ALIAS = "challenger"
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'notebooks' / 'mlflow.db').resolve().as_posix()}"
)
DATABASE_CONFIG = PROJECT_ROOT / "config" / "local_settings.ini"


class CustomerRequest(BaseModel):
    customer_id: str = Field(min_length=1)


class RegisteredModelService:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_columns = None
        self.version = None

    def load(self):
        if self.model is not None:
            return

        mlflow.set_tracking_uri(TRACKING_URI)
        client = MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        model = mlflow.sklearn.load_model(MODEL_URI)
        run = client.get_run(version.run_id)
        logged_models = client.search_logged_models(
            experiment_ids=[run.info.experiment_id], max_results=100
        )
        preprocessor_info = next(
            (item for item in logged_models
             if item.source_run_id == version.run_id and item.name == "preprocessor"),
            None,
        )
        if preprocessor_info is None:
            raise RuntimeError(
                "The registered challenger model is missing its notebook preprocessor. "
                "Run scripts/register_notebook_preprocessor.py once, then restart the API."
            )
        preprocessor = mlflow.sklearn.load_model(
            f"models:/{preprocessor_info.model_id}"
        )

        feature_columns = list(preprocessor.feature_names_in_)
        output_count = len(preprocessor.get_feature_names_out())
        model_feature_count = getattr(model, "n_features_in_", None) or None
        if model_feature_count is None:
            signature = mlflow.models.get_model_info(MODEL_URI).signature
            input_spec = next(iter(signature.inputs), None) if signature else None
            if input_spec is not None and len(input_spec.shape) == 2:
                model_feature_count = input_spec.shape[1]
        if output_count != model_feature_count:
            raise RuntimeError(
                f"Preprocessor outputs {output_count} features, but the registered model "
                f"expects {model_feature_count}."
            )

        self.model = model
        self.preprocessor = preprocessor
        self.feature_columns = feature_columns
        self.version = str(version.version)

    def schema(self):
        self.load()
        numeric_columns = set(self.preprocessor.transformers_[0][2])
        return {
            "registered_model": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "model_version": self.version,
            "features": [
                {"name": column, "numeric": column in numeric_columns}
                for column in self.feature_columns
            ],
        }

    def predict(self, values: dict):
        self.load()
        missing = [name for name in self.feature_columns if name not in values]
        extra = [name for name in values if name not in self.feature_columns]
        if missing or extra:
            raise ValueError(f"Input fields mismatch; missing={missing}, unexpected={extra}.")

        raw_row = pd.DataFrame(
            [{name: values[name] for name in self.feature_columns}],
            columns=self.feature_columns,
        )
        prepared_row = self.preprocessor.transform(raw_row)
        predicted_code = int(self.model.predict(prepared_row)[0])
        class_codes = [int(code) for code in self.model.classes_]
        if predicted_code not in {0, 1} or 0 not in class_codes:
            raise ValueError("The registered model returned an unexpected outcome label.")
        bad_probability = float(
            self.model.predict_proba(prepared_row)[0][class_codes.index(0)]
        )
        return {
            "predicted_label": "Bad" if predicted_code == 0 else "Good",
            "bad_probability": bad_probability,
            "registered_model": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "model_version": self.version,
        }


model_service = RegisteredModelService()
app = FastAPI(title="Bad Debt Customer Prediction API", version="2.0.0")


@lru_cache(maxsize=1)
def get_database_engine(database_url: str):
    return create_engine(database_url, pool_pre_ping=True)


def get_database_url():
    if not DATABASE_CONFIG.is_file():
        raise FileNotFoundError(
            "Create config/local_settings.ini from config/local_settings.ini.example "
            "and enter your MySQL connection URL there."
        )
    settings = configparser.ConfigParser()
    settings.read(DATABASE_CONFIG, encoding="utf-8")
    database_url = settings.get("database", "url", fallback="").strip()
    if not database_url or "USERNAME:PASSWORD" in database_url:
        raise ValueError("Add your MySQL connection URL to config/local_settings.ini.")
    return database_url


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return files("bad_debt_prediction").joinpath("web/index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    try:
        model_service.load()
    except (MlflowException, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ready",
        "registered_model": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": model_service.version,
    }


@app.get("/schema")
def schema():
    try:
        return model_service.schema()
    except (MlflowException, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict")
def predict(payload: dict):
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), dict):
        raise HTTPException(status_code=422, detail="Send a JSON object with a features object.")
    try:
        return model_service.predict(payload["features"])
    except (MlflowException, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict-customer")
def predict_customer(payload: CustomerRequest):
    customer_id = payload.customer_id.strip()
    if not customer_id:
        raise HTTPException(status_code=422, detail="Customer ID cannot be blank.")

    try:
        database_url = get_database_url()
    except (FileNotFoundError, configparser.Error, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        model_service.load()
    except (MlflowException, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    columns = ["Customer", *model_service.feature_columns]
    selected_columns = ", ".join(f"`{column}`" for column in columns)
    query = text(
        f"SELECT {selected_columns} FROM `bad_debt`.`customer_history` "
        "WHERE `Customer` = :customer_id LIMIT 1"
    )
    try:
        with get_database_engine(database_url).connect() as connection:
            row = connection.execute(
                query, {"customer_id": customer_id}
            ).mappings().first()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not query bad_debt.customer_history. Check the database URL, table, and columns.",
        ) from exc

    if row is None:
        raise HTTPException(status_code=404, detail="Customer ID was not found.")

    try:
        result = model_service.predict(
            {name: row[name] for name in model_service.feature_columns}
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"customer_id": customer_id, **result}
