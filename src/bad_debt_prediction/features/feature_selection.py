import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from bad_debt_prediction.data.versioning import write_full_dataset_version
from bad_debt_prediction.models.evaluate import evaluate_models
from bad_debt_prediction.models.train import build_models, train_models
from bad_debt_prediction.preprocessing.feature_type_detector import FeatureTypeDetector
from bad_debt_prediction.preprocessing.preprocess import build_preprocessor
from bad_debt_prediction.utils.tracking import (
    configure_mlflow, file_sha256, log_model_run, log_tracking_summary,
)


def _encoded_feature_map(preprocessor, numerical_features, categorical_features):
    """Map transformed columns (including one-hot levels) to source features."""
    mapping = list(numerical_features)
    categorical_pipeline = preprocessor.named_transformers_["categorical"]
    encoder = categorical_pipeline.named_steps["encoder"]
    for feature, categories in zip(categorical_features, encoder.categories_):
        mapping.extend([feature] * len(categories))
    transformed_count = len(preprocessor.get_feature_names_out())
    if len(mapping) != transformed_count:
        raise ValueError("Could not map transformed columns back to original features.")
    return mapping


def _aggregate_importance(values, mapping):
    scores = np.asarray(values, dtype=float).reshape(-1)
    if len(scores) != len(mapping):
        raise ValueError("Feature importance length does not match transformed feature map.")
    return pd.Series(scores, index=mapping).groupby(level=0, sort=False).sum().sort_values(ascending=False)


def _validation_pr_auc(model, X, y, bad_label):
    probabilities = model.predict_proba(X)[:, list(model.classes_).index(bad_label)]
    return average_precision_score((np.asarray(y) == bad_label).astype(int), probabilities)


def _top_features_from_shap(X_train, y_train, feature_types, random_state, sample_size):
    import shap

    if "XGBoost" not in build_models(random_state):
        raise ImportError("XGBoost is required to create V2 SHAP features.")
    preprocessor = build_preprocessor(
        feature_types["numerical_features"], feature_types["categorical_features"]
    )
    transformed = preprocessor.fit_transform(X_train)
    xgb = build_models(random_state)["XGBoost"]
    xgb.fit(transformed, y_train)
    rng = np.random.default_rng(random_state)
    count = min(sample_size, transformed.shape[0])
    sample_indices = np.sort(rng.choice(transformed.shape[0], size=count, replace=False))
    sample = transformed[sample_indices]
    if hasattr(sample, "toarray"):
        sample = sample.toarray()
    shap_values = shap.TreeExplainer(xgb).shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = np.stack(shap_values, axis=-1)
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = np.mean(np.abs(shap_values), axis=-1)
    importance = _aggregate_importance(
        np.mean(np.abs(shap_values), axis=0),
        _encoded_feature_map(preprocessor, feature_types["numerical_features"],
                             feature_types["categorical_features"]),
    )
    return importance


def _model_importance(model, preprocessor, feature_types):
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        raw = np.mean(np.abs(np.asarray(model.coef_)), axis=0)
    else:
        raise TypeError(f"Model {type(model).__name__} does not expose feature importance.")
    return _aggregate_importance(
        raw,
        _encoded_feature_map(preprocessor, feature_types["numerical_features"],
                             feature_types["categorical_features"]),
    )


def run_feature_study(
    v1_path: Path,
    output_dir: Path,
    version_dir: Path,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 123,
    positive_label: str = "Bad",
    shap_sample_size: int = 10000,
    tracking_config: dict | None = None,
) -> dict:
    """Select V2/V3 features on training data, then compare all sets on one holdout."""
    mlflow = configure_mlflow(version_dir.parent.parent, tracking_config or {})
    study_id = str(uuid.uuid4())
    data = pd.read_csv(v1_path)
    target = "OUTCOME"
    if target not in data.columns:
        raise ValueError(f"V1 must contain target column {target!r}.")
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data[target])
    if positive_label not in label_encoder.classes_:
        raise ValueError(f"Positive label {positive_label!r} is absent from V1.")
    bad_label = int(label_encoder.transform([positive_label])[0])
    X = data.drop(columns=target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y, shuffle=True
    )
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train, y_train, test_size=validation_size, random_state=random_state,
        stratify=y_train, shuffle=True,
    )

    feature_types = FeatureTypeDetector.detect_feature_types(
        data, target_column=target
    )
    fit_preprocessor = build_preprocessor(
        feature_types["numerical_features"], feature_types["categorical_features"]
    )
    X_fit_transformed = fit_preprocessor.fit_transform(X_fit)
    X_validation_transformed = fit_preprocessor.transform(X_validation)
    validation_models = train_models(build_models(random_state), X_fit_transformed, y_fit)
    validation_rows = [
        {"Model": name, "Validation_PR_AUC_Bad": _validation_pr_auc(
            model, X_validation_transformed, y_validation, bad_label
        )}
        for name, model in validation_models.items()
    ]
    validation_results = pd.DataFrame(validation_rows).sort_values(
        "Validation_PR_AUC_Bad", ascending=False, kind="stable"
    )
    selected_model_name = str(validation_results.iloc[0]["Model"])

    v2_importance = _top_features_from_shap(
        X_train, y_train, feature_types, random_state, shap_sample_size
    )
    top30 = v2_importance.head(30).index.tolist()

    full_train_preprocessor = build_preprocessor(
        feature_types["numerical_features"], feature_types["categorical_features"]
    )
    full_train_transformed = full_train_preprocessor.fit_transform(X_train)
    selected_model = build_models(random_state)[selected_model_name]
    selected_model.fit(full_train_transformed, y_train)
    v3_importance = _model_importance(selected_model, full_train_preprocessor, feature_types)
    top20 = v3_importance.head(20).index.tolist()

    output_dir.mkdir(parents=True, exist_ok=True)
    version_dir.mkdir(parents=True, exist_ok=True)
    validation_results.to_csv(output_dir / "feature_model_selection_validation.csv", index=False)
    validation_results.to_csv(version_dir / "feature_model_selection_validation.csv", index=False)
    v2_ranking = pd.DataFrame({"rank": range(1, len(v2_importance) + 1),
                               "feature": v2_importance.index,
                               "mean_abs_shap": v2_importance.values})
    v3_ranking = pd.DataFrame({"rank": range(1, len(v3_importance) + 1),
                               "feature": v3_importance.index,
                               "importance": v3_importance.values})
    v2_ranking.to_csv(output_dir / "v2_shap_feature_ranking.csv", index=False)
    v2_ranking.to_csv(version_dir / "v2_shap_feature_ranking.csv", index=False)
    v3_ranking.to_csv(output_dir / "v3_selected_model_feature_ranking.csv", index=False)
    v3_ranking.to_csv(version_dir / "v3_selected_model_feature_ranking.csv", index=False)

    v2_data = data[top30 + [target]]
    v3_data = data[top20 + [target]]
    v2_path = version_dir / "v2" / "top_30_shap.csv"
    v3_path = version_dir / "v3" / "top_20_selected_model.csv"
    v2_manifest = write_full_dataset_version(
        v2_data, v2_path, target_column=target, version="v2",
        description="Top 30 original features ranked by training-only XGBoost SHAP mean absolute value.",
    )
    v3_manifest = write_full_dataset_version(
        v3_data, v3_path, target_column=target, version="v3",
        description=f"Top 20 features ranked by training-only {selected_model_name} importance; model chosen by inner validation PR-AUC.",
    )
    dataset_hashes = {
        "v1": file_sha256(v1_path),
        "v2": file_sha256(v2_path),
        "v3": file_sha256(v3_path),
    }
    details = {
        "test_size": test_size,
        "validation_size_within_training": validation_size,
        "random_state": random_state,
        "positive_label": positive_label,
        "selection_metric": "Validation PR-AUC (Bad)",
        "v3_model": selected_model_name,
        "v3_validation_pr_auc_bad": float(validation_results.iloc[0]["Validation_PR_AUC_Bad"]),
        "v2_shap_sample_size": min(shap_sample_size, len(X_train)),
        "v2_features": top30,
        "v3_features": top20,
    }
    (version_dir / "selection_details.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )
    manifest_path = version_dir / "feature_sets.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["versions"]["v2"].update({
        "status": "materialized",
        "feature_columns": top30,
        "ranking_artifact": "artifacts/v2_shap_feature_ranking.csv",
    })
    manifest["versions"]["v2"].pop("finalize_at", None)
    manifest["versions"]["v3"].update({
        "status": "materialized",
        "model": selected_model_name,
        "feature_columns": top20,
        "validation_metric": "PR-AUC (Bad)",
        "validation_score": details["v3_validation_pr_auc_bad"],
        "ranking_artifact": "artifacts/v3_selected_model_feature_ranking.csv",
    })
    manifest["versions"]["v3"].pop("finalize_at", None)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    all_rows = []
    model_run_ids = []
    datasets = {"v1": (X, X_train, X_test), "v2": (X[top30], X_train[top30], X_test[top30]),
                "v3": (X[top20], X_train[top20], X_test[top20])}
    for version, (_, version_train, version_test) in datasets.items():
        types = FeatureTypeDetector.detect_feature_types(
            pd.concat([version_train, pd.Series(y_train, index=version_train.index, name=target)], axis=1),
            target_column=target,
        )
        prep = build_preprocessor(types["numerical_features"], types["categorical_features"])
        train_matrix = prep.fit_transform(version_train)
        test_matrix = prep.transform(version_test)
        final_models = train_models(build_models(random_state), train_matrix, y_train)
        rows = evaluate_models(final_models, train_matrix, y_train, test_matrix, y_test,
                               positive_label=bad_label)
        rows.insert(0, "Feature_Set", version)
        all_rows.append(rows)
        if mlflow is not None:
            for model_name, model in final_models.items():
                model_artifacts = [version_dir / version / "schema.json"] \
                    if model_name == selected_model_name else []
                model_rows = rows.loc[rows["Model"] == model_name]
                model_metrics = {}
                for row in model_rows.to_dict(orient="records"):
                    prefix = "train_" if row["Result_For"] == "Training" else "test_"
                    model_metrics.update({f"{prefix}{key}": value for key, value in row.items()
                                          if key not in {"Feature_Set", "Model", "Result_For"}})
                wrapped_model = Pipeline([
                    ("preprocessor", prep),
                    ("classifier", model),
                ])
                artifact_model = wrapped_model if model_name == selected_model_name else None
                model_params = model.get_params(deep=False)
                model_params.update({
                    "dataset_version": version,
                    "feature_count": version_train.shape[1],
                    "test_size": test_size,
                    "random_state": random_state,
                    "positive_label": positive_label,
                    "v3_selection_model": selected_model_name,
                    "model_artifact_logged": model_name == selected_model_name,
                    "dataset_sha256": dataset_hashes[version],
                })
                model_run_ids.append(log_model_run(
                    mlflow=mlflow,
                    run_name=f"{study_id[:8]}-{version}-{model_name}",
                    model=artifact_model,
                    params=model_params,
                    metrics=model_metrics,
                    tags={"pipeline_stage": "feature_study", "study_id": study_id,
                          "dataset_version": version, "feature_set": version,
                          "model_name": model_name,
                          "dataset_sha256": dataset_hashes[version]},
                    artifacts=model_artifacts,
                ))
    comparison = pd.concat(all_rows, ignore_index=True)
    comparison.to_csv(output_dir / "feature_set_model_comparison.csv", index=False)
    comparison.to_csv(version_dir / "feature_set_model_comparison.csv", index=False)
    comparison.to_excel(output_dir / "feature_set_model_comparison.xlsx", index=False)
    if mlflow is not None:
        summary_artifacts = [
            version_dir / "feature_sets.yaml",
            version_dir / "selection_details.json",
            version_dir / "feature_model_selection_validation.csv",
            version_dir / "feature_set_model_comparison.csv",
            version_dir / "v2_shap_feature_ranking.csv",
            version_dir / "v3_selected_model_feature_ranking.csv",
            version_dir / "v1" / "schema.json",
            version_dir / "v2" / "schema.json",
            version_dir / "v3" / "schema.json",
        ]
        selection_metrics = {
            f"validation_{metric_key}_pr_auc_bad": float(row["Validation_PR_AUC_Bad"])
            for _, row in validation_results.iterrows()
            for metric_key in [str(row["Model"]).lower().replace(" ", "_")]
        }
        log_tracking_summary(
            mlflow=mlflow,
            run_name=f"{study_id[:8]}-feature-study-summary",
            params={"test_size": test_size, "validation_size": validation_size,
                    "random_state": random_state, "v1_feature_count": X.shape[1],
                    "v2_feature_count": len(top30), "v3_feature_count": len(top20),
                    "v3_selection_model": selected_model_name,
                    "v2_shap_sample_size": min(shap_sample_size, len(X_train)),
                    "v1_dataset_sha256": dataset_hashes["v1"],
                    "v2_dataset_sha256": dataset_hashes["v2"],
                    "v3_dataset_sha256": dataset_hashes["v3"]},
            metrics=selection_metrics,
            tags={"pipeline_stage": "feature_study_summary", "study_id": study_id,
                  "dataset_versions": "v1,v2,v3", "selected_v3_model": selected_model_name},
            artifacts=summary_artifacts,
        )
    return {"comparison": comparison, "validation": validation_results,
            "selected_model": selected_model_name, "v2_manifest": v2_manifest,
            "v3_manifest": v3_manifest, "v2_path": v2_path, "v3_path": v3_path,
            "mlflow_run_ids": model_run_ids, "mlflow_study_id": study_id}
