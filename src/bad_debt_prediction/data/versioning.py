import json
from pathlib import Path

import pandas as pd


def write_full_dataset_version(
    data: pd.DataFrame,
    output_path: Path,
    target_column: str = "OUTCOME",
    version: str = "v1",
    description: str | None = None,
) -> dict:
    """Write the full-feature V1 snapshot and a non-sensitive schema manifest."""
    if target_column not in data.columns:
        raise ValueError(f"Target column {target_column!r} was not found.")
    if data.empty:
        raise ValueError("Cannot version an empty dataset.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    feature_columns = [column for column in data.columns if column != target_column]
    manifest = {
        "version": version,
        "description": description or "Full approved feature set after configured notebook cleaning.",
        "file": output_path.name,
        "format": "csv",
        "rows": int(len(data)),
        "target_column": target_column,
        "target_counts": {
            str(label): int(count)
            for label, count in data[target_column].value_counts(dropna=False).items()
        },
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "dtypes": {column: str(data[column].dtype) for column in data.columns},
    }
    schema_path = output_path.parent / "schema.json"
    schema_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
