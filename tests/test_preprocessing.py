import pandas as pd
import pytest

from bad_debt_prediction.preprocessing.feature_type_detector import FeatureTypeDetector
from bad_debt_prediction.preprocessing.missing_handler import MissingValueHandler
from bad_debt_prediction.preprocessing.preprocess import build_preprocessor


def test_feature_type_detector_excludes_target_and_lists_numeric_subtypes():
    data = pd.DataFrame({
        "amount": [1.0, 2.0],
        "count": [1, 2],
        "group": ["a", "b"],
        "OUTCOME": ["Bad", "Good"],
    })

    result = FeatureTypeDetector.detect_feature_types(data, "OUTCOME")

    assert result["numerical_features"] == ["amount", "count"]
    assert result["categorical_features"] == ["group"]
    assert "OUTCOME" not in result["numerical_features"]
    assert "amount" in result["continuous_features"]
    assert "count" in result["discrete_features"]


def test_missing_handler_applies_configured_fill_and_drops_rows():
    data = pd.DataFrame({"a": [None, 2.0, None], "b": [None, None, "x"]})

    filled = MissingValueHandler.fill_values(data, {"b": "missing"})
    kept = MissingValueHandler.drop_rows_all_missing(data, ["a", "b"])

    assert filled.loc[0, "b"] == "missing"
    assert len(kept) == 2
    assert list(kept.index) == [1, 2]


def test_missing_handler_rejects_unapproved_unknown_columns():
    with pytest.raises(ValueError, match="Columns not found"):
        MissingValueHandler.fill_values(pd.DataFrame({"a": [1]}), {"b": 0})


def test_preprocessor_fits_train_and_accepts_unseen_category():
    train = pd.DataFrame({"amount": [1.0, None, 3.0], "kind": ["a", "b", "a"]})
    test = pd.DataFrame({"amount": [2.0], "kind": ["new-category"]})
    preprocessor = build_preprocessor(["amount"], ["kind"])

    train_matrix = preprocessor.fit_transform(train)
    test_matrix = preprocessor.transform(test)

    assert train_matrix.shape[0] == 3
    assert test_matrix.shape == (1, train_matrix.shape[1])
