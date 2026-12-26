"""FastAPI app for local and containerized model inference."""

from importlib.resources import files

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from bad_debt_prediction.prediction_service import PredictionService

service = PredictionService()
app = FastAPI(title="Bad Debt Risk Demonstration", version="1.0.0")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return files("bad_debt_prediction").joinpath("web/index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    try:
        service.model
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ready", "model_version": service.version}


@app.get("/schema")
def schema():
    try:
        return service.public_schema()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict")
def predict(payload: dict):
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), dict):
        raise HTTPException(status_code=422, detail="Send a JSON object with a features object.")
    try:
        return service.predict(payload["features"])
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422 if isinstance(exc, ValueError) else 503,
                            detail=str(exc)) from exc
