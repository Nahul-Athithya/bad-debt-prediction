from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

from bad_debt_prediction.data.data_loader import load_all_data
from bad_debt_prediction.data.data_merger import merge_dataset
from bad_debt_prediction.data.data_validation import DataValidator
from bad_debt_prediction.features.feature_engineering import create_eda_reports
from bad_debt_prediction.models.evaluate import evaluate_models
from bad_debt_prediction.models.train import build_models, train_models
from bad_debt_prediction.preprocessing.feature_type_detector import FeatureTypeDetector
from bad_debt_prediction.preprocessing.missing_handler import MissingValueHandler
from bad_debt_prediction.preprocessing.preprocess import build_preprocessor
from bad_debt_prediction.data.versioning import write_full_dataset_version
from bad_debt_prediction.utils.tracking import configure_mlflow, file_sha256, log_model_run


def get_project_root() -> Path:
    """Resolve the working project checkout when installed as a package."""
    working_directory = Path.cwd()
    if (working_directory / "config" / "config.yaml").is_file():
        return working_directory
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = get_project_root()


def load_config(path: Path | None = None) -> dict:
    config_path = path or get_project_root() / "config" / "config.yaml"
    with config_path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def run_pipeline(config: dict | None = None) -> dict:
    """Run ingestion, integration, quality checks, cleaning, training and evaluation."""
    config = config or load_config()
    data_cfg, clean_cfg = config["data"], config["cleaning"]
    project_root = get_project_root()
    output_dir = project_root / config["outputs"]["directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    mlflow = configure_mlflow(project_root, config.get("tracking", {}))

    raw_dir = project_root / data_cfg["raw_dir"]
    datasets = load_all_data(raw_dir, data_cfg.get("sheets", {}))
    left_name = Path(data_cfg.get("primary_file", "Data")).stem
    right_name = Path(data_cfg.get("additional_file", "Additional_Info")).stem
    if left_name not in datasets or right_name not in datasets:
        raise ValueError(f"Expected raw datasets {left_name!r} and {right_name!r}; found {list(datasets)}")
    key = data_cfg["merge_key"]
    for name, frame in datasets.items():
        DataValidator.validate_dataframe(frame, name)
        DataValidator.validate_merge_key(frame, key, name)

    merged = merge_dataset(datasets[left_name], datasets[right_name], key=key,
                           how=data_cfg.get("merge_how", "left"))
    DataValidator.validate_required_columns(merged, [key, data_cfg["target"]], "Merged data")
    DataValidator.validate_merge_key(merged, key, "Merged data")
    duplicate_report = DataValidator.generate_duplicate_report(merged, key)
    duplicate_report.to_csv(output_dir / "duplicate_report.csv", index=False)
    merged = merged.drop_duplicates(subset=[key], keep="first").copy()

    rejected = data_cfg.get("rejected_target_value")
    if rejected is not None:
        merged = merged.loc[merged[data_cfg["target"]] != rejected].copy()

    missing_report = DataValidator.generate_missing_report(merged)
    missing_report.to_csv(output_dir / "missing_report_before_cleaning.csv")
    create_eda_reports(merged, output_dir)

    # Match the experiment notebook's all-missing row rule. The notebook formed
    # this list from six named fields plus numeric columns at positions [4:63].
    numeric_columns = merged.select_dtypes(include="number").columns.tolist()
    start, stop = clean_cfg.get("drop_rows_all_missing_numeric_positions", [4, 63])
    all_missing_columns = clean_cfg.get("drop_rows_all_missing_columns", [])
    all_missing_columns += numeric_columns[start:stop]
    all_missing_columns = list(dict.fromkeys(c for c in all_missing_columns if c in merged.columns))
    if all_missing_columns:
        merged = MissingValueHandler.drop_rows_all_missing(merged, all_missing_columns)

    # Notebook drops selected columns, but config is tolerant of a column absent
    # in a compatible data refresh while still recording what was removed.
    approved_drops = [col for col in clean_cfg.get("drop_columns", []) if col in merged.columns]
    merged = MissingValueHandler.drop_approved_columns(merged, approved_drops)
    approved_fills = {col: value for col, value in clean_cfg.get("fill_values", {}).items()
                      if col in merged.columns}
    merged = MissingValueHandler.fill_values(merged, approved_fills)
    if merged[data_cfg["target"]].isna().any():
        raise ValueError("Target contains missing values after notebook cleaning rules.")
    merged.to_pickle(output_dir / "cleaned_data.pkl")
    write_full_dataset_version(
        merged,
        project_root / "data" / "versions" / "v1" / "full.csv",
        target_column=data_cfg["target"],
    )
    v1_path = project_root / "data" / "versions" / "v1" / "full.csv"
    dataset_sha256 = file_sha256(v1_path)

    target = data_cfg["target"]
    types = FeatureTypeDetector.detect_feature_types(merged, target)
    X, target_values = merged.drop(columns=target), merged[target]
    encoder = LabelEncoder()
    y = encoder.fit_transform(target_values)
    positive_label = config["training"].get("positive_label", "Bad")
    if positive_label not in encoder.classes_:
        raise ValueError(f"Configured positive label {positive_label!r} is absent: {list(encoder.classes_)}")
    positive_encoded = int(encoder.transform([positive_label])[0])

    train_cfg = config["training"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=train_cfg["test_size"], random_state=train_cfg["random_state"],
        stratify=y if train_cfg.get("stratify", True) else None, shuffle=True)
    preprocessor = build_preprocessor(types["numerical_features"], types["categorical_features"])
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    models = train_models(build_models(train_cfg["random_state"]), X_train_transformed, y_train)
    results = evaluate_models(models, X_train_transformed, y_train,
                              X_test_transformed, y_test, positive_label=positive_encoded)
    results.to_csv(output_dir / "model_comparison.csv", index=False)
    results.to_excel(output_dir / "model_comparison.xlsx", index=False)
    if mlflow is not None:
        tracking_artifacts = [
            output_dir / "model_comparison.csv",
            project_root / "data" / "versions" / "v1" / "schema.json",
        ]
        for model_name, model in models.items():
            model_rows = results.loc[results["Model"] == model_name]
            metrics = {}
            for row in model_rows.to_dict(orient="records"):
                prefix = "train_" if row["Result_For"] == "Training" else "test_"
                metrics.update({f"{prefix}{key}": value for key, value in row.items()
                                if key not in {"Model", "Result_For"}})
            wrapped_model = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", model),
            ])
            model_params = model.get_params(deep=False)
            model_params.update({
                "test_size": train_cfg["test_size"],
                "random_state": train_cfg["random_state"],
                "feature_count": X.shape[1],
                "positive_label": positive_label,
                "dataset_sha256": dataset_sha256,
            })
            log_model_run(
                mlflow=mlflow,
                run_name=f"baseline-v1-{model_name}",
                model=wrapped_model,
                params=model_params,
                metrics=metrics,
                tags={"pipeline_stage": "baseline", "dataset_version": "v1",
                      "feature_set": "full", "model_name": model_name,
                      "dataset_sha256": dataset_sha256},
                artifacts=tracking_artifacts,
            )
    return {"merged_data": merged, "feature_types": types, "label_classes": encoder.classes_,
            "models": models, "results": results, "output_dir": output_dir}
