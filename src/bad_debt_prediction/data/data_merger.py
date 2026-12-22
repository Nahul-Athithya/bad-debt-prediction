import pandas as pd


def merge_dataset(
    left_data: pd.DataFrame,
    right_data: pd.DataFrame,
    key: str = "Customer",
    how: str = "left",
    validate: str | None = None
) -> pd.DataFrame:

    # Validate input types
    if not isinstance(left_data, pd.DataFrame):
        raise TypeError("left_data must be a pandas DataFrame")

    if not isinstance(right_data, pd.DataFrame):
        raise TypeError("right_data must be a pandas DataFrame")

    # Validate merge key
    if key not in left_data.columns:
        raise KeyError(f"'{key}' not found in left_data")

    if key not in right_data.columns:
        raise KeyError(f"'{key}' not found in right_data")

    # Validate null values in merge keys
    if left_data[key].isnull().any():
        raise ValueError(f"Null values found in left_data['{key}']")

    if right_data[key].isnull().any():
        raise ValueError(f"Null values found in right_data['{key}']")

    # Perform merge
    merged_data = pd.merge(
        left=left_data,
        right=right_data,
        how=how,
        on=key,
        validate=validate,
        suffixes=("_left", "_right")
    )

    return merged_data
