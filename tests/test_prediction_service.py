import numpy as np
import pytest
from fastapi.testclient import TestClient

from bad_debt_prediction.prediction_service import PredictionService
from bad_debt_prediction.web_app import app, service as app_service


class StubModel:
    classes_ = np.array([0, 1])

    def predict(self, frame):
        return np.array([0])

    def predict_proba(self, frame):
        return np.array([[0.8, 0.2]])


def valid_v3_record(service):
    values = {}
    for column in service.schema["feature_columns"]:
        dtype = service.schema["dtypes"][column]
        values[column] = "sample" if dtype == "str" else 1
    return values


def test_prediction_service_validates_and_returns_bad_probability():
    service = PredictionService()
    service._model = StubModel()

    result = service.predict(valid_v3_record(service))

    assert result == {
        "predicted_label": "Bad",
        "bad_probability": pytest.approx(0.8),
        "model_version": "v3",
    }


def test_prediction_service_rejects_missing_and_unexpected_fields():
    service = PredictionService()
    values = valid_v3_record(service)
    values.pop("RISK_SCORE")
    values["not_a_feature"] = 1

    with pytest.raises(ValueError, match="Input fields mismatch"):
        service.predict(values)


def test_prediction_service_rejects_non_numeric_values():
    service = PredictionService()
    service._model = StubModel()
    values = valid_v3_record(service)
    values["RISK_SCORE"] = "high"

    with pytest.raises(ValueError, match="must be numeric"):
        service.predict(values)


def test_prediction_api_exposes_schema_and_returns_prediction():
    app_service._model = StubModel()
    client = TestClient(app)
    home_response = client.get("/")
    schema_response = client.get("/schema")
    assert home_response.status_code == 200
    assert "Bad Debt Risk Demonstration" in home_response.text
    assert schema_response.status_code == 200
    assert schema_response.json()["version"] == "v3"
    record = valid_v3_record(app_service)

    response = client.post("/predict", json={"features": record})

    assert response.status_code == 200
    assert response.json()["predicted_label"] == "Bad"
    assert response.json()["bad_probability"] == pytest.approx(0.8)
