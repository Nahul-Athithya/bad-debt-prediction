import pandas as pd


class MissingValueHandler:

    @staticmethod
    def fill_values(data: pd.DataFrame, values: dict) -> pd.DataFrame:
        """Apply explicit, notebook-approved per-column fill values."""
        missing_columns = [col for col in values if col not in data.columns]
        if missing_columns:
            raise ValueError(f"Columns not found: {missing_columns}")
        return data.fillna(value=values)


    @staticmethod
    def drop_approved_columns(
        data: pd.DataFrame,
        columns_to_drop: list
    ) -> pd.DataFrame:

        if not columns_to_drop:
            return data.copy()

        missing_columns = [
            col for col in columns_to_drop
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        cleaned_data = data.drop(
            columns=columns_to_drop
        )

        return cleaned_data

    @staticmethod
    def drop_rows_all_missing(
        data: pd.DataFrame,
        columns: list
    ) -> pd.DataFrame:

        if not columns:
            raise ValueError(
                "At least one column must be provided."
            )

        missing_columns = [
            col for col in columns
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        cleaned_data = data.dropna(
            subset=columns,
            how="all"
        )

        return cleaned_data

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

        return missing_report.sort_values(
            by="missing_counts",
            ascending=False
        )
