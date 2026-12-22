from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def build_models(random_state: int = 123):
    """Return the candidate classifiers used by the experiment notebook."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=random_state, class_weight={0: 2, 1: 1}
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=3, random_state=random_state,
            class_weight={0: 2, 1: 1}, n_jobs=1
        ),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(random_state=random_state, eval_metric="logloss")
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(random_state=random_state, verbosity=-1)
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(random_seed=random_state, verbose=0)
    except ImportError:
        pass
    return models


def train_models(models: dict, X_train, y_train) -> dict:
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
    return trained
