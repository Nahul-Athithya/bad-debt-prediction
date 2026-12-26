"""ZenML orchestration for the versioned feature-set study.

ZenML artifacts contain only manifests, paths, and run metadata. Dataset rows
remain in the DVC-managed local files; MLflow continues to track model runs.
"""

import json
from pathlib import Path

import yaml
from zenml import pipeline, step

from bad_debt_prediction.features.feature_selection import run_feature_study


@step(enable_cache=False)
def validate_feature_versions(version_dir: str) -> dict:
    """Check that the declared versioned inputs exist and match their schemas."""
    root = Path(version_dir)
    manifest_path = root / "feature_sets.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Feature-set manifest not found: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    versions = manifest.get("versions", {})
    expected = {
        "v1": ("v1/full.csv", "v1/schema.json"),
        "v2": ("v2/top_30_shap.csv", "v2/schema.json"),
        "v3": ("v3/top_20_selected_model.csv", "v3/schema.json"),
    }
    checked = {}
    for name, (dataset_rel, schema_rel) in expected.items():
        dataset_path, schema_path = root / dataset_rel, root / schema_rel
        if name not in versions:
            raise ValueError(f"Version {name} is missing from {manifest_path}.")
        if not dataset_path.is_file() or not schema_path.is_file():
            raise FileNotFoundError(f"Dataset or schema is missing for {name}.")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if schema.get("target_column") != "OUTCOME":
            raise ValueError(f"{name} schema must declare OUTCOME as its target.")
        if not schema.get("feature_columns"):
            raise ValueError(f"{name} schema has no feature columns.")
        checked[name] = {
            "dataset_path": str(dataset_path.resolve()),
            "schema_path": str(schema_path.resolve()),
            "rows": int(schema["rows"]),
            "feature_count": int(schema["feature_count"]),
        }
    return {"version_dir": str(root.resolve()), "versions": checked}


@step(enable_cache=False)
def execute_feature_study(
    validated_versions: dict,
    output_dir: str,
    test_size: float,
    random_state: int,
    positive_label: str,
    tracking_config: dict,
) -> dict:
    """Run feature selection, fair evaluation, and the existing MLflow logging."""
    version_dir = Path(validated_versions["version_dir"])
    result = run_feature_study(
        v1_path=Path(validated_versions["versions"]["v1"]["dataset_path"]),
        output_dir=Path(output_dir),
        version_dir=version_dir,
        test_size=test_size,
        random_state=random_state,
        positive_label=positive_label,
        tracking_config=tracking_config,
    )
    return {
        "study_id": result["mlflow_study_id"],
        "selected_v3_model": result["selected_model"],
        "candidate_run_count": len(result["mlflow_run_ids"]),
        "comparison_path": str((version_dir / "feature_set_model_comparison.csv").resolve()),
        "v2_dataset_path": str(Path(result["v2_path"]).resolve()),
        "v3_dataset_path": str(Path(result["v3_path"]).resolve()),
        "versions": ["v1", "v2", "v3"],
    }


@step(enable_cache=False)
def verify_study_outputs(study: dict) -> dict:
    """Fail the pipeline if the expected evaluation/version outputs are absent."""
    expected_paths = [
        study["comparison_path"], study["v2_dataset_path"], study["v3_dataset_path"]
    ]
    missing = [path for path in expected_paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Feature study did not produce expected files: {missing}")
    if study["candidate_run_count"] <= 0:
        raise ValueError("Feature study returned no model run identifiers.")
    return {**study, "verified": True, "verified_output_count": len(expected_paths)}


@pipeline(enable_cache=False)
def feature_study_pipeline(
    version_dir: str,
    output_dir: str,
    test_size: float,
    random_state: int,
    positive_label: str,
    tracking_config: dict,
):
    """Validate versioned data, run the study, and verify its outputs."""
    versions = validate_feature_versions(version_dir)
    study = execute_feature_study(
        versions,
        output_dir,
        test_size,
        random_state,
        positive_label,
        tracking_config,
    )
    verify_study_outputs(study)
