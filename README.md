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
