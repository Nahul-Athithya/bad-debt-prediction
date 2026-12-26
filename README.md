# Bad debt prediction

Automated data preparation and model evaluation for the bad debt classification
project. The package provides the notebook-matching baseline pipeline and a
leakage-aware comparison of the full, SHAP-selected, and validation-model-selected
feature sets.

## Install

Python 3.10 or newer is required. From the repository root, install the complete
development environment with:

```powershell
python -m pip install -r requirements-dev.txt
```

For a runtime environment that does not need DVC or pytest, use
`python -m pip install -r requirements.txt`.

## Run

Run the notebook-style full-feature training and evaluation pipeline:

```powershell
bad-debt-pipeline
```

Create or refresh V2/V3 feature sets and compare all three on the fixed holdout:

```powershell
bad-debt-pipeline --feature-study
```

The commands require the two source workbooks under `data/raw/` and the V1 DVC
dataset for the feature study. Reports are written to `artifacts/`; the
versioned feature lists, schema manifests, and aggregate comparisons are under
`data/versions/`.

## Tests

Run automated tests with:

```powershell
python -m pytest
```

Tests use small temporary dataframes and do not need the private raw workbooks.

## Data versioning

Git tracks code, schemas, feature-set definitions, DVC pointers, and aggregate
results. DVC tracks the dataset snapshots. The current DVC cache is local; set a
shared DVC remote before cloning the data versions to another machine. See
[`data/versions/README.md`](data/versions/README.md) for refresh steps.

## MLflow tracking

Run metadata is logged to the local SQLite database `mlflow.db`; model and
artifact files are stored under `mlartifacts/`. The baseline
pipeline creates one run per candidate model. The feature study creates one run
per model and feature set, plus a study summary. All candidate runs record the
feature-set version, parameters, and train/test metrics; the validation-selected
candidate also logs its fitted preprocessing/model artifact for each feature
set. Runs include non-row-level metadata files. The model artifacts use
cloudpickle for the third-party estimator pipeline, so load artifacts only from
a trusted MLflow store. The tracking URI and experiment name can be changed in
`config/config.yaml`.

Open the local experiment UI from the repository root with:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## ZenML orchestration

The optional ZenML entry point orchestrates the feature study in three steps:
validate the V1/V2/V3 manifests and files, execute feature selection/evaluation
with the existing MLflow logging, then verify the expected comparison and data
version outputs. ZenML stores step metadata and output paths; dataset rows stay
in their DVC-managed files.

Install the orchestration extra if you are not using the development requirements,
then run the pipeline from the repository root:

```powershell
python -m pip install -e ".[orchestration]"
bad-debt-pipeline --zenml-feature-study
```

ZenML records a pipeline run in its active local stack. Its local stack must be
initialized for the current user before the first run; this can be done with
`zenml init` from the repository root. The orchestration and baseline CLI paths
remain optional with respect to each other.

## Prediction website and Docker

The FastAPI demonstration serves a schema-driven form at `/` and exposes
`/schema`, `/predict`, and `/health`. It returns a predicted class and estimated
Bad probability. Request values are not written to files or MLflow. The public
page identifies the result as a prototype, not a lending decision, and tells
users not to submit real customer information.

Install the serving dependencies and export the selected V3 CatBoost artifact
from the existing MLflow run:

```powershell
python -m pip install -e ".[serving,tracking]"
python scripts/export_approved_model.py
$env:BAD_DEBT_MODEL_PATH = "$PWD/artifacts/deployment/catboost_v3.joblib"
uvicorn bad_debt_prediction.web_app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The model export is under ignored `artifacts/`,
not in Git. Start the same app in Docker with `docker compose up --build`; the
Compose file mounts that model folder read-only at `/models`.

For Railway, deploy the root `Dockerfile` (Railway detects a root Dockerfile
automatically; see [Railway Dockerfiles](https://docs.railway.com/builds/dockerfiles)),
attach a persistent volume mounted at `/models`, and place the exported
`catboost_v3.joblib` there (see [Railway volumes](https://docs.railway.com/volumes)).
The app reads the model path from `BAD_DEBT_MODEL_PATH` (default
`/models/catboost_v3.joblib`), uses the checked-in V3 schema, and exposes `/health`
for the Railway service health check. Keep model
artifacts out of public Git. Railway deployment still needs a connected source
repository, account access, volume setup, and final launch approval.
