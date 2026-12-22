from pathlib import Path

import pandas as pd


def create_eda_reports(data: pd.DataFrame, output_dir: Path) -> dict:
    """Save compact numerical, categorical and missing-value summaries."""
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric = data.select_dtypes(include="number")
    categorical = data.select_dtypes(include=["object", "string", "category"])
    missing = pd.DataFrame({
        "missing_count": data.isna().sum(),
        "missing_percentage": data.isna().mean().mul(100),
        "dtype": data.dtypes.astype(str),
    }).sort_values("missing_count", ascending=False)
    numerical_summary = numeric.describe().T
    categorical_summary = pd.DataFrame({
        "unique_values": categorical.nunique(dropna=False),
        "most_frequent": categorical.apply(
            lambda col: col.mode(dropna=False).iloc[0] if not col.empty else None
        ),
    })
    missing.to_csv(output_dir / "eda_missingness.csv")
    numerical_summary.to_csv(output_dir / "eda_numerical_summary.csv")
    categorical_summary.to_csv(output_dir / "eda_categorical_summary.csv")
    return {"missingness": missing, "numerical": numerical_summary,
            "categorical": categorical_summary}
