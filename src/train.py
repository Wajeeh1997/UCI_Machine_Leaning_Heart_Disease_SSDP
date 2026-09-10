"""
Nested cross-validation model comparison.

Why nested CV: a single train/test split on n=302 gives a noisy
performance estimate, and picking hyperparameters via CV on the *same*
folds used to report performance optimistically biases the reported
score. Nested CV separates these two concerns:
  - INNER loop (GridSearchCV, k=config.N_INNER_FOLDS): selects
    hyperparameters.
  - OUTER loop (RepeatedStratifiedKFold, k=config.N_OUTER_FOLDS,
    repeated config.N_REPEATS times): gives an (approximately) unbiased
    estimate of generalization performance for the *tuning procedure*,
    not a single lucky hyperparameter set.

This is slower than a single CV pass but is the textbook-correct way
to both select and evaluate a model on a small dataset.
"""

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split,
)
from sklearn.pipeline import Pipeline

from src import config
from src.models import get_model_grids
from src.preprocessing import build_preprocessor, get_X_y, load_clean_frame

warnings.filterwarnings("ignore")

SCORING = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([
        ("pre", build_preprocessor()),
        ("clf", estimator),
    ])


def nested_cv_evaluate(X, y, name, estimator, param_grid, outer_cv, inner_k):
    """
    Run nested CV for one model. Returns per-outer-fold metrics plus the
    best hyperparameters chosen at each outer fold (useful to check
    hyperparameter stability across folds).
    """
    pipe = make_pipeline(estimator)
    fold_records = []
    best_params_per_fold = []

    t0 = time.time()
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        inner_cv = StratifiedKFold(n_splits=inner_k, shuffle=True,
                                    random_state=config.RANDOM_STATE)
        search = GridSearchCV(
            pipe, param_grid, scoring="roc_auc", cv=inner_cv,
            n_jobs=-1, refit=True,
        )
        search.fit(X_train, y_train)
        best_params_per_fold.append(search.best_params_)

        y_pred = search.predict(X_test)
        y_proba = search.predict_proba(X_test)[:, 1]

        fold_records.append({
            "model": name,
            "fold": fold_idx,
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "f1": f1_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
        })
    elapsed = time.time() - t0
    print(f"[train] {name}: nested CV done in {elapsed:.1f}s "
          f"({len(fold_records)} outer folds)")
    return fold_records, best_params_per_fold


def get_dev_holdout_split():
    """
    Single upfront split: `dev` (used for ALL nested CV model
    comparison and final model fitting) vs. `holdout` (touched ONLY by
    src/evaluate.py, exactly once, at the very end). This keeps the
    final reported test metrics honest — no model ever sees or
    influences selection using the holdout rows.
    """
    df = load_clean_frame()
    X, y = get_X_y(df)
    X_dev, X_holdout, y_dev, y_holdout = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE,
    )
    return X_dev, X_holdout, y_dev, y_holdout


def run_all_models():
    X, _, y, _ = get_dev_holdout_split()

    outer_cv = RepeatedStratifiedKFold(
        n_splits=config.N_OUTER_FOLDS, n_repeats=config.N_REPEATS,
        random_state=config.RANDOM_STATE,
    )

    grids = get_model_grids()
    all_records = []
    hyperparam_log = {}

    for name, (estimator, grid) in grids.items():
        records, best_params = nested_cv_evaluate(
            X, y, name, estimator, grid, outer_cv, config.N_INNER_FOLDS,
        )
        all_records.extend(records)
        hyperparam_log[name] = best_params

    results_df = pd.DataFrame(all_records)
    results_df.to_csv(config.TABLES_DIR / "nested_cv_fold_results.csv", index=False)

    with open(config.TABLES_DIR / "hyperparameter_log.json", "w") as f:
        json.dump(hyperparam_log, f, indent=2, default=str)

    return results_df, hyperparam_log


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df
        .groupby("model")[["accuracy", "roc_auc", "f1", "precision", "recall"]]
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.sort_values("roc_auc_mean", ascending=False)
    summary.to_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    return summary


def fit_final_models(X, y, grids, hyperparam_log):
    """
    Refit each model on the FULL dataset using the most frequently
    selected hyperparameter combination across outer folds (a simple,
    transparent way to pick a single deployable config from nested CV,
    rather than re-running a fresh top-level GridSearchCV which would
    reintroduce the very optimism nested CV was used to avoid measuring).
    """
    final_models = {}
    for name, (estimator, _grid) in grids.items():
        param_list = hyperparam_log[name]
        # majority-vote the hyperparameter dict across folds
        param_strs = [json.dumps(p, sort_keys=True, default=str) for p in param_list]
        most_common = max(set(param_strs), key=param_strs.count)
        best_params = json.loads(most_common)

        pipe = make_pipeline(estimator)
        pipe.set_params(**best_params)
        pipe.fit(X, y)
        final_models[name] = pipe
        joblib.dump(pipe, config.MODELS_DIR / f"{name}.joblib")
    return final_models


if __name__ == "__main__":
    results_df, hyperparam_log = run_all_models()
    summary = summarize_results(results_df)
    print("\n=== Nested CV Performance Summary (mean ± std across "
          f"{config.N_OUTER_FOLDS}x{config.N_REPEATS} outer folds) ===")
    print(summary[["roc_auc_mean", "roc_auc_std", "accuracy_mean",
                    "f1_mean"]].round(4).to_string())

    X, _, y, _ = get_dev_holdout_split()
    grids = get_model_grids()
    final_models = fit_final_models(X, y, grids, hyperparam_log)
    print(f"\nFinal models refit on full data and saved to {config.MODELS_DIR}")
