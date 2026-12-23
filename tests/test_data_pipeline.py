import pandas as pd
import pytest

from bad_debt_prediction.data.data_merger import merge_dataset
from bad_debt_prediction.data.data_validation import DataValidator
from bad_debt_prediction.data.loader_factory import LoaderFactory
from bad_debt_prediction.data.strategies.csv_loader import CSVLoader


def test_merge_dataset_performs_left_join_and_suffixes_columns():
    left = pd.DataFrame({"Customer": [1, 2], "value": [10, 20]})
    right = pd.DataFrame({"Customer": [1], "value": [99], "extra": ["x"]})

    merged = merge_dataset(left, right, key="Customer", how="left", validate="one_to_one")

    assert merged.shape == (2, 4)
    assert merged.loc[0, "value_left"] == 10
    assert merged.loc[0, "value_right"] == 99
    assert pd.isna(merged.loc[1, "extra"])


def test_merge_dataset_rejects_null_or_non_unique_merge_keys():
    left = pd.DataFrame({"Customer": [1, 2]})
    right_with_null = pd.DataFrame({"Customer": [1, None]})
    right_duplicate = pd.DataFrame({"Customer": [1, 1]})

    with pytest.raises(ValueError, match="Null values"):
        merge_dataset(left, right_with_null)
    with pytest.raises(pd.errors.MergeError):
        merge_dataset(left, right_duplicate, validate="one_to_one")


def test_loader_factory_selects_csv_and_rejects_unsupported_type(tmp_path):
    assert LoaderFactory.get_loader(tmp_path / "input.csv").__class__.__name__ == "CSVLoader"
    with pytest.raises(ValueError, match="Unsupported file format"):
        LoaderFactory.get_loader(tmp_path / "input.parquet")


def test_csv_loader_reads_and_validates_temporary_dataset(tmp_path):
    path = tmp_path / "small.csv"
    expected = pd.DataFrame({"Customer": [1, 2], "value": [3.0, 4.0]})
    expected.to_csv(path, index=False)

    loaded = CSVLoader().load(path)

    pd.testing.assert_frame_equal(loaded, expected)


def test_validator_reports_duplicate_and_missing_percentages():
    data = pd.DataFrame({"Customer": [1, 1, 2], "value": [None, 3, 4]})

    duplicates = DataValidator.generate_duplicate_report(data, key="Customer")
    missing = DataValidator.generate_missing_report(data)

    assert duplicates.loc[1, "duplicate_rows"] == 1
    assert duplicates.loc[1, "duplicate_percentage"] == pytest.approx(100 / 3)
    assert missing.loc["value", "missing_counts"] == 1
    assert missing.loc["value", "missing_percentage"] == pytest.approx(100 / 3)
