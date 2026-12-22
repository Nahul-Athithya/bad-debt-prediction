import pandas as pd


class DataValidator:

    @staticmethod
    def validate_dataframe(data: pd.DataFrame, name: str):

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f"{name} must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(
                f"{name} is empty."
            )

        print(f"\n{'=' * 50}")
        print(f"DATA VALIDATION: {name}")
        print(f"{'=' * 50}")

        print(f"Shape: {data.shape}")

        print(f"Duplicate rows: {data.duplicated().sum()}")

        print(
            f"Total missing values: {data.isnull().sum().sum()}"
        )

        print("\nData types:")
        print(data.dtypes.value_counts())

        return True

    @staticmethod
    def validate_required_columns(
        data: pd.DataFrame,
        required_columns: list,
        name: str
    ):

        missing_columns = [
            column
            for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{name} is missing required columns: "
                f"{missing_columns}"
            )

        return True

    @staticmethod
    def validate_merge_key(
        data: pd.DataFrame,
        key: str,
        name: str
    ):

        if key not in data.columns:
            raise ValueError(
                f"Merge key '{key}' not found in {name}."
            )

        if data[key].isnull().any():
            raise ValueError(
                f"Missing values detected in merge key "
                f"'{key}' of {name}."
            )

        return True

    # -----------------------------------------
    # DUPLICATE REPORT
    # -----------------------------------------

    @staticmethod
    def generate_duplicate_report(
        data: pd.DataFrame,
        key: str = None
    ) -> pd.DataFrame:

        total_rows = len(data)
        if total_rows == 0:
            raise ValueError("Cannot report duplicates for an empty dataset.")

        # Exact duplicate rows
        exact_duplicates = data.duplicated().sum()

        duplicate_data = [
            {
                "duplicate_type": "Exact duplicate rows",
                "duplicate_rows": exact_duplicates,
                "duplicate_percentage": (
                    exact_duplicates / total_rows
                ) * 100,
                "total_rows": total_rows
            }
        ]

        # Duplicate records based on a specific key
        if key is not None:

            if key not in data.columns:
                raise ValueError(
                    f"Column '{key}' not found in dataset."
                )

            duplicate_key_rows = data.duplicated(
                subset=[key]
            ).sum()

            duplicate_data.append(
                {
                    "duplicate_type": f"Duplicate {key}",
                    "duplicate_rows": duplicate_key_rows,
                    "duplicate_percentage": (
                        duplicate_key_rows / total_rows
                    ) * 100,
                    "total_rows": total_rows
                }
            )

        duplicate_report = pd.DataFrame(duplicate_data)

        return duplicate_report

    # -----------------------------------------
    # MISSING VALUE REPORT
    # -----------------------------------------

    @staticmethod
    def generate_missing_report(
        data: pd.DataFrame
    ) -> pd.DataFrame:

        missing_counts = data.isnull().sum()

        missing_percentage = (
            missing_counts / len(data)
        ) * 100

        missing_report = pd.DataFrame({

            "missing_counts": missing_counts,

            "missing_percentage": missing_percentage,

            "data_type": data.dtypes.astype(str)

        })

        missing_report = missing_report.sort_values(
            by="missing_counts",
            ascending=False
        )

        return missing_report
