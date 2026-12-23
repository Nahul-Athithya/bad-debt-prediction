import numpy as np

from bad_debt_prediction.models.evaluate import evaluate_model


class FixedBinaryClassifier:
    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.array([0, 0, 1, 1])

    def predict_proba(self, X):
        return np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])


def test_evaluation_uses_bad_as_positive_probability_and_counts():
    y = np.array([0, 0, 1, 1])
    X = np.zeros((len(y), 1))

    result = evaluate_model(FixedBinaryClassifier(), X, y, "fixed", "Testing", positive_label=0)

    assert result["Recall (Bad)"] == 1.0
    assert result["Precision (Bad)"] == 1.0
    assert result["ROC-AUC (Bad)"] == 1.0
    assert result["PR-AUC (Bad)"] == 1.0
    assert result["Correctly Predicted Bad (TP)"] == 2
    assert result["Wrongly Predicted Bad (FP)"] == 0
    assert result["Correctly Predicted Good (TN)"] == 2
    assert result["Wrongly Predicted Good (FN)"] == 0
