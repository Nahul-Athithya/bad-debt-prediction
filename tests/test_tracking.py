import math

from bad_debt_prediction.utils.tracking import metric_key, numeric_metrics, safe_params


def test_tracking_helpers_normalize_and_filter_values():
    metrics = numeric_metrics({"Bad Recall": 0.5, "count": 3, "not_finite": math.nan,
                               "label": "Bad"}, prefix="test_")

    assert metrics == {"test_bad_recall": 0.5, "test_count": 3.0}
    assert metric_key("ROC-AUC (Bad)") == "roc_auc_bad"
    assert safe_params({"weights": {0: 2, 1: 1}})["weights"] == '{"0": 2, "1": 1}'
