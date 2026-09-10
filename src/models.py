"""
Model zoo: candidate estimators and their hyperparameter search grids.

Covers five model families spanning different inductive biases —
linear (Logistic Regression), margin-based (SVM), instance-based (KNN),
bagging (Random Forest), and boosting (Gradient Boosting / XGBoost) —
so the final comparison reflects a genuine model search rather than
tuning a single favorite algorithm.
"""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src import config


def get_model_grids():
    """
    Returns dict: name -> (estimator, param_grid).
    Params are prefixed 'clf__' to match the Pipeline step name used in
    src.train (preprocessor -> 'pre', estimator -> 'clf').
    """
    grids = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
            {
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__penalty": ["l2"],
                "clf__solver": ["lbfgs"],
            },
        ),
        "svm_rbf": (
            SVC(probability=True, random_state=config.RANDOM_STATE),
            {
                "clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.01, 0.1, 1],
                "clf__kernel": ["rbf"],
            },
        ),
        "knn": (
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
        ),
        "random_forest": (
            # NOTE: n_estimators/max_features kept to single well-established
            # defaults (200 trees, sqrt) to keep the nested-CV grid search
            # tractable on modest hardware; max_depth and min_samples_leaf
            # (the parameters that most affect this dataset's small n=241
            # training folds) are still searched.
            RandomForestClassifier(
                n_estimators=200, max_features="sqrt",
                random_state=config.RANDOM_STATE,
            ),
            {
                "clf__max_depth": [3, 5, 7, None],
                "clf__min_samples_leaf": [1, 2, 4],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=config.RANDOM_STATE),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__max_depth": [2, 3],
                "clf__subsample": [0.8, 1.0],
            },
        ),
        "xgboost": (
            XGBClassifier(
                random_state=config.RANDOM_STATE,
                eval_metric="logloss",
            ),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
        ),
    }
    return grids
