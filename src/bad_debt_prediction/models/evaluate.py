import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


def evaluate_model(model, X, y, model_name: str, result_for: str,
                   positive_label=0) -> dict:
    predictions = model.predict(X)
    classes = list(model.classes_)
    positive_index = classes.index(positive_label)
    probabilities = model.predict_proba(X)[:, positive_index]
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[1, 0]).ravel()
    return {
        "Model": model_name,
        "Result_For": result_for,
        "Accuracy": accuracy_score(y, predictions),
        "Recall (Bad)": recall_score(y, predictions, pos_label=positive_label, zero_division=0),
        "Precision (Bad)": precision_score(y, predictions, pos_label=positive_label, zero_division=0),
        "F1 (Bad)": f1_score(y, predictions, pos_label=positive_label, zero_division=0),
        "ROC-AUC (Bad)": roc_auc_score((pd.Series(y) == positive_label).astype(int), probabilities),
        "PR-AUC (Bad)": average_precision_score((pd.Series(y) == positive_label).astype(int), probabilities),
        "Correctly Predicted Bad (TP)": int(tp),
        "Wrongly Predicted Bad (FP)": int(fp),
        "Correctly Predicted Good (TN)": int(tn),
        "Wrongly Predicted Good (FN)": int(fn),
    }


def evaluate_models(models: dict, X_train, y_train, X_test, y_test,
                    positive_label=0) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        rows.append(evaluate_model(model, X_train, y_train, name, "Training", positive_label))
        rows.append(evaluate_model(model, X_test, y_test, name, "Testing", positive_label))
    return pd.DataFrame(rows)
