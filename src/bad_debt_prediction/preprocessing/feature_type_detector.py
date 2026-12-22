import pandas as pd


class FeatureTypeDetector:

    @staticmethod
    def detect_feature_types(
        data: pd.DataFrame,
        target_column: str,
        exclude_columns: list = None
    ) -> dict:

        # Validate input
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(
                "Input DataFrame is empty."
            )

        if target_column not in data.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        exclude_columns = exclude_columns or []

        # Validate excluded columns
        missing_columns = [
            col for col in exclude_columns
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        # Remove target and excluded columns
        feature_data = data.drop(
            columns=[target_column] + exclude_columns
        )

        # Numerical features
        numerical_features = (
            feature_data
            .select_dtypes(
                include=["int", "float", "number"]
            )
            .columns.tolist()
        )

        # Categorical features
        categorical_features = (
            feature_data
            .select_dtypes(
                include=["object", "string", "category"]
            )
            .columns.tolist()
        )

        other_features = [
            col for col in feature_data.columns
            if col not in numerical_features + categorical_features
        ]
        if other_features:
            raise TypeError(f"Unsupported feature types in columns: {other_features}")

        # # Continuous and discrete numerical features
        # continuous_features = [
        #     col for col in numerical_features
        #     if pd.api.types.is_float_dtype(
        #         feature_data[col]
        #     )
        # ]

        # discrete_features = [
        #     col for col in numerical_features
        #     if pd.api.types.is_integer_dtype(
        #         feature_data[col]
        #     )
        # ]

        return {
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
            "continuous_features": [
                col for col in numerical_features
                if pd.api.types.is_float_dtype(feature_data[col])
            ],
            "discrete_features": [
                col for col in numerical_features
                if pd.api.types.is_integer_dtype(feature_data[col])
            ],
            # "continuous_features": continuous_features,
            # "discrete_features": discrete_features,
            "excluded_columns": exclude_columns
        }
