import json

import pandas as pd

from bad_debt_prediction.data.versioning import write_full_dataset_version
from bad_debt_prediction.features.feature_selection import _aggregate_importance


def test_dataset_version_writes_data_and_target_schema(tmp_path):
    data = pd.DataFrame({"OUTCOME": ["Bad", "Good"], "score": [1.0, 2.0]})
    csv_path = tmp_path / "v1" / "full.csv"

    manifest = write_full_dataset_version(data, csv_path)

    pd.testing.assert_frame_equal(pd.read_csv(csv_path), data, check_dtype=False)
    assert manifest["version"] == "v1"
    assert manifest["feature_columns"] == ["score"]
    schema = json.loads((csv_path.parent / "schema.json").read_text(encoding="utf-8"))
    assert schema["rows"] == 2
    assert schema["target_counts"] == {"Bad": 1, "Good": 1}


def test_importance_aggregation_combines_one_hot_levels():
    aggregated = _aggregate_importance([0.2, 0.3, 0.5], ["amount", "color", "color"])

    assert aggregated["color"] == 0.8
    assert aggregated["amount"] == 0.2
    assert aggregated.index[0] == "color"
