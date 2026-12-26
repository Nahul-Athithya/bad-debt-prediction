# Bad Debt Prediction: Project Walkthrough

This guide describes the project through **Step 9: the prediction website and deployment preparation**. It maps the experiment notebook into maintainable code, explains each project file, and shows how data and results move through the system.

## Project purpose and current state

The project predicts the OUTCOME label (Bad or Good) from customer features. It preserves the approved notebook cleaning rules, trains candidate classifiers, and compares three feature sets on one fixed holdout.

| Version | Features | Definition |
|---|---:|---|
| V1 | 91 | Approved features after notebook-aligned cleaning |
| V2 | 30 | XGBoost SHAP mean absolute attribution, calculated from training data |
| V3 | 20 | Selected model feature importance; current selected model is CatBoost |

The schemas describe 91,822 rows in each dataset. DVC stores dataset snapshots; Git stores pointer files, schemas, and the feature-set manifest.

Completed project stages:

1. Reproduced the notebook data preparation and evaluation in reusable modules.
2. Defined V1/V2/V3 and versioned their datasets with DVC.
3. Added leakage-aware feature selection and shared-holdout evaluation.
4. Added packaging, CLI, and automated tests.
5. Added MLflow experiment tracking.
6. Added an optional ZenML DAG around the existing feature study.
7. Added a Docker image and Compose configuration for inference.
8. Added GitHub Actions CI for automated tests and wheel build.
9. Added a browser form and FastAPI prediction endpoints using the approved V3 CatBoost artifact.

Step 10, a public Railway launch with monitoring, is prepared but not completed. It needs a connected source repository, Railway account access, a model volume, and final launch approval.

## End-to-end workflow

```text
Raw workbooks in data/raw/
  -> loaders and loader factory
  -> validate dataframes and Customer keys
  -> left merge on Customer
  -> duplicate report; keep first Customer; remove rejected outcome
  -> missingness and EDA reports
  -> configured notebook cleaning rules
  -> write V1 CSV and schema (DVC-managed)
  -> detect types; encode target; stratified 80/20 split, seed 123
  -> fit preprocessing on train only; train candidates; evaluate
  -> MLflow baseline runs

V1 CSV
  -> fixed outer train/test split
  -> inner validation selects V3 ranking model by Bad PR-AUC
  -> XGBoost training-only SHAP ranking creates V2 (30 features)
  -> selected model training-only importance creates V3 (20 features)
  -> evaluate every candidate on all three sets and same test rows
  -> comparison reports and MLflow runs

Optional ZenML:
  validate versions -> execute existing study -> verify outputs
```

### Entry points

- python main.py or bad-debt-pipeline runs the baseline ingestion-to-evaluation path in services/model_service.py.
- python main.py --feature-study or bad-debt-pipeline --feature-study runs feature selection and fair comparison in features/feature_selection.py.
- python main.py --zenml-feature-study or bad-debt-pipeline --zenml-feature-study runs that same feature study through ZenML. It requires the orchestration extra and an initialized local ZenML stack.

The two feature-study options are alternatives. Baseline starts from raw workbooks and refreshes V1. Feature study starts from the DVC-managed V1 CSV.

## Folder and file guide

### Repository root

- **main.py** — Thin script entry point; calls bad_debt_prediction.cli.main().
- **README.md** — Quick install, run, test, DVC, MLflow, and ZenML instructions.
- **PROJECT_WALKTHROUGH.md** — This detailed reference.
- **pyproject.toml** — Package metadata, Python version, dependencies/extras, console command, package discovery, pytest defaults. Dependency extras separate boosting, feature selection, DVC, MLflow, and ZenML.
- **requirements.txt** — Runtime editable package plus boosting, feature-selection, and tracking dependencies.
- **requirements-dev.txt** — Development editable package plus DVC, ZenML, build, and pytest dependencies.
- **.gitignore** — Excludes virtual environments, generated reports/logs, raw data, MLflow files, and local ZenML state. Source, schemas, and DVC pointer files stay in Git.
- **.dvcignore** — Excludes local/generated files from DVC operations.
- **Dockerfile** — Builds the serving image with FastAPI, CatBoost runtime support, the checked-in V3 schema, and Uvicorn. The model artifact is mounted at runtime.
- **deployment/constraints.txt** — Pins NumPy, pandas, scikit-learn, and CatBoost to the versions used when the selected model was serialized.
- **compose.yaml** — Runs the local container on port 8000 and mounts the ignored model folder read-only at /models.
- **.dockerignore** — Keeps raw data, dataset snapshots, MLflow files, reports, notebooks, and tests out of the serving image.
- **.github/workflows/ci.yml** — Runs pytest on Python 3.11, 3.12, and 3.13 on pushes and pull requests; builds a wheel on Python 3.13.
- **scripts/export_approved_model.py** — Exports the latest V3 CatBoost MLflow pipeline to ignored artifacts/deployment/ and writes a provenance manifest.
- **test_loader.py** — Legacy manual script to load and print raw data; not an automated pytest function and requires private workbooks.
- **test_data_validator.py** — Legacy manual validator script that imports the helper in test_all.py.
- **test_all.py** — Legacy manual merge, duplicate, and missingness inspection. Automated tests are under tests/.

### config/

- **config/config.yaml** — Central runtime policy: source folder/sheets, merge key Customer, target OUTCOME, join type, rejected target value, approved fills/drops, all-missing row rule, split settings, output folder, and MLflow settings. Cleaning policy is reviewable in YAML rather than hidden in code.

### notebooks/

- **notebooks/experiment.ipynb** — Original exploratory/modeling reference. It reads Data.xlsm sheet DataV2 and Additional_Info.xlsx; merges by Customer; investigates duplicates and missingness; cleans; encodes; preprocesses; splits; trains; evaluates. Initial cells use an absolute machine-specific path, while the package resolves repository-relative paths from config. Notebook is provenance/context; src/ is the maintainable execution path.

### src/bad_debt_prediction/

- **__init__.py** — Declares the top-level Python package.
- **cli.py** — Parses baseline, direct study, and ZenML study flags; loads config and project root; dispatches. ZenML is imported lazily so normal paths do not require it.

#### data/

- **data/__init__.py** — Package marker.
- **data/data_loader.py** — Walks the raw-data directory, asks LoaderFactory for a loader for each file, and returns frames keyed by file stem. Errors if raw folder is missing.
- **data/loader_factory.py** — Maps xlsx/xls/xlsm to ExcelLoader and csv to CSVLoader; unsupported file suffixes fail. Passes the configured Excel sheet through.
- **data/data_merger.py** — Validates DataFrame types, merge-key presence, and null keys; uses pandas merge with configurable join and _left/_right suffixes. Supports optional cardinality validation, but baseline currently does not set it.
- **data/data_validation.py** — DataValidator checks non-empty frames, required fields, and non-null merge keys. Produces exact-duplicate/key-duplicate counts and percentages, plus missing counts, percentages, and dtypes.
- **data/versioning.py** — Writes dataset CSV and adjacent schema.json with version, description, row count, target distribution, feature names/count, format, and dtypes. DVC staging is separate.
- **data/strategies/__init__.py** — Package marker.
- **data/strategies/base_loader.py** — Abstract template: check file, call concrete reader, reject empty data, return frame.
- **data/strategies/csv_loader.py** — Reads CSV using pandas.
- **data/strategies/excel_loader.py** — Reads selected Excel sheet using pandas and openpyxl.

#### features/

- **features/__init__.py** — Package marker.
- **features/feature_engineering.py** — Writes EDA CSV reports: missingness, numerical describe statistics, and categorical unique counts/modes. Summarizes data without deciding cleaning policy.
- **features/feature_selection.py** — Feature study implementation:
  1. Reads V1, encodes OUTCOME, identifies Bad, and makes seeded stratified outer 80/20 split.
  2. Splits outer training again into fit/validation data. Preprocessing and models fit on fit rows; V3 ranking model is chosen by validation PR-AUC for Bad.
  3. Fits XGBoost on outer training data and computes SHAP on a seeded sample of up to 10,000 training rows. One-hot attributions are aggregated back to original columns; top 30 make V2.
  4. Fits the selected model on outer training data; aggregates source-column importances; top 20 make V3.
  5. Writes V2/V3 CSV and schemas, details/rankings, and updates feature_sets.yaml.
  6. Trains each candidate on each feature set. Each preprocessor fits only on its training rows; all versions use the same outer test rows. Writes comparisons and logs MLflow candidate and summary runs.

#### preprocessing/

- **preprocessing/__init__.py** — Package marker.
- **preprocessing/feature_type_detector.py** — Separates numeric and categorical columns after target/exclusion removal. Reports continuous/discrete numeric columns. Errors on unsupported data types.
- **preprocessing/missing_handler.py** — Applies explicit fills, approved column drops, and removal of rows missing across all selected columns. Checks requested names.
- **preprocessing/preprocess.py** — Builds a ColumnTransformer: numeric median imputation and standard scaling; categorical most-frequent imputation and one-hot encoding that ignores unseen test categories. Caller fits on training rows and transforms test rows.

#### models/

- **models/__init__.py** — Package marker.
- **models/train.py** — Builds Logistic Regression, Decision Tree, Random Forest, and optional XGBoost/LightGBM/CatBoost if installed. train_models fits each estimator on the supplied matrix.
- **models/evaluate.py** — Computes Accuracy, Bad Recall/Precision/F1, ROC-AUC, PR-AUC, and confusion counts. evaluate_models records training and testing results. Callers pass encoded Bad as positive class.
- **models/predict.py** — Empty legacy placeholder. Active inference is implemented in prediction_service.py and web_app.py.

#### services/

- **services/__init__.py** — Package marker.
- **services/model_service.py** — Baseline run_pipeline orchestrator:
  1. Loads config and raw datasets; validates frames and keys.
  2. Left-merges on Customer; writes duplicate report, keeps first Customer, filters rejected outcome.
  3. Writes missingness/EDA reports; removes rows all-missing across configured fields; drops approved columns and fills configured values.
  4. Saves cleaned pickle and V1 CSV/schema.
  5. Detects types, encodes target, makes stratified split, fits preprocessing on train, trains/evaluates candidates, writes CSV/XLSX, logs MLflow runs.
  get_project_root supports checkout/package execution; load_config reads YAML.

#### utils/

- **utils/__init__.py** — Package marker.
- **utils/tracking.py** — MLflow helpers: SQLite metadata URI and local artifact directory by default; experiment lookup/creation; parameter serialization; metric normalization/finite filtering; SHA-256 hashes; run logging for params, metrics, tags, files, and optional sklearn models. Estimator artifacts use cloudpickle; load only from trusted stores.
- **utils/helpers.py** — Empty placeholder in the current checkout; no helper functions are currently defined here.
- **utils/logger.py** — Empty placeholder in the current checkout; current validation/report messages are printed directly or handled by MLflow utilities.

#### orchestration/

- **orchestration/__init__.py** — Package marker.
- **orchestration/zenml_pipeline.py** — Optional ZenML DAG. validate_feature_versions checks the manifest and V1/V2/V3 file/schema presence and returns metadata/path values only. execute_feature_study calls existing run_feature_study and returns IDs/counts/output paths. verify_study_outputs checks files and run count. Caching is disabled so a repeated run does not skip MLflow side effects. ZenML orchestrates; DVC and MLflow retain data-versioning and model-tracking jobs.

#### Prediction website and inference

- **prediction_service.py** — Lazily loads the approved joblib pipeline, reads the selected feature schema, validates fields/types, builds the input DataFrame, and returns the predicted label and Bad probability. It does not persist request rows.
- **web_app.py** — FastAPI routes: / serves the UI, /schema describes inputs, /predict validates and predicts, and /health reports model readiness.
- **web/index.html** — Responsive schema-driven form. Shows predicted class/probability and explains that the public demo is not a lending decision and should not receive real customer information.

### data/versions/

- **feature_sets.yaml** — Dataset contract: family, target, split settings, paths, counts, selection methods/features, current selected model/score, and ranking references.
- **selection_details.json** — Most recent study parameters and selected feature lists: split seed, validation fraction, positive label, SHAP sample size, V3 model/score.
- **README.md** — Explains Git/DVC storage and gives refresh/study commands.
- **v1/schema.json, v2/schema.json, v3/schema.json** — Non-row-level descriptions of each dataset: target, row count/distribution, feature names/count, and dtypes.
- **v1/full.csv.dvc, v2/top_30_shap.csv.dvc, v3/top_20_selected_model.csv.dvc** — Git-tracked DVC pointer files for large CSV snapshots.
- **v1/.gitignore, v2/.gitignore, v3/.gitignore** — DVC-generated patterns that keep snapshots out of Git.
- **CSV snapshots** — Local DVC-materialized data. Store the content with DVC, not as normal Git blobs.

### .dvc/

- **.dvc/config** — Empty in the current checkout. No DVC remote is configured, so another machine cannot retrieve snapshots with dvc pull until a remote is configured/populated.
- **.dvc/.gitignore** — Excludes local DVC state/cache from Git.

### tests/

Tests use small temporary frames/fake estimators; they do not need private source workbooks.

- **tests/test_data_pipeline.py** — Merge behavior and errors, loader selection, CSV reading, duplicate and missing reports.
- **tests/test_preprocessing.py** — Type detection, missing handling, requested-column validation, and unseen test categories.
- **tests/test_prediction.py** — Positive-class metrics/confusion counts with deterministic fake classifier.
- **tests/test_versioning_and_feature_selection.py** — Dataset/schema output and aggregation of one-hot importances to source features.
- **tests/test_tracking.py** — Metric normalization, finite filtering, parameter serialization.
- **tests/test_prediction_service.py** — Prediction input validation, Bad-probability mapping, and API responses using a stub model.

## Important behavior and boundaries

- Customer is the merge key; baseline uses a left join. Duplicate customers are reported and first row retained to match the notebook. Although merge code supports cardinality validation, baseline does not currently request it.
- YAML defines approved cleaning. Baseline drops configured all-missing rows, drops approved columns, then fills approved values. Train-time preprocessors also have imputers as a safeguard.
- Feature selection uses only outer training rows. Every feature version is evaluated against the same outer test rows; each transformer fits on that version's training data only.
- Schemas show 84,341 Good and 7,481 Bad rows. Review Bad PR-AUC, recall, and precision together; accuracy alone can hide minority-class performance.
- DVC versions data; MLflow tracks model experiments/artifacts; ZenML tracks pipeline execution and step metadata.

## Main outputs

- **artifacts/** — Reports, feature rankings, selection results, model comparisons (CSV/XLSX); ignored by Git.
- **data/versions/** — Version snapshots plus tracked metadata and pointers.
- **mlflow.db and mlartifacts/** — Local MLflow database/artifacts; ignored by Git.
- **artifacts/deployment/** — Exported inference model and provenance manifest. Ignored by Git; local Docker mounts it at /models.
- **ZenML local state** — Local stack state; .zen/ is ignored if created in the repository.

## Commands for a new contributor

Run from repository root in PowerShell:

```powershell
# Install full development dependencies, including ZenML
python -m pip install -r requirements-dev.txt

# Baseline, from raw workbooks to evaluation
bad-debt-pipeline

# Fair feature study
bad-debt-pipeline --feature-study

# Initialize local ZenML once, then orchestrate the feature study
zenml init
bad-debt-pipeline --zenml-feature-study

# Automated tests
python -m pytest

# Export the approved model and run the prediction website locally
python scripts/export_approved_model.py
$env:BAD_DEBT_MODEL_PATH = "$PWD/artifacts/deployment/catboost_v3.joblib"
uvicorn bad_debt_prediction.web_app:app --host 127.0.0.1 --port 8000

# Run the same app in Docker
docker compose up --build
```

Baseline requires private workbooks under data/raw/. Feature study also requires local DVC materialization of V1. The inference app needs the exported model artifact. Railway deployment remains pending repository/account setup and final launch approval.
