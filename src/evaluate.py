"""
Holdout evaluation & statistical model comparison.

Nested CV (src/train.py) tells us the expected generalization
performance of each *tuning procedure*. This module complements that
with a single held-out test set to produce the visual artifacts
(ROC curves, confusion matrices, calibration) reviewers expect, and a
McNemar's test to check whether the top two models' errors on that
test set differ by more than chance.
"""

import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
    accuracy_score, brier_score_loss, f1_score, roc_auc_score,
)
from statsmodels.stats.contingency_tables import mcnemar

from src import config
from src.models import get_model_grids
from src.train import get_dev_holdout_split

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk", font_scale=0.75)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def get_holdout_split():
    """
    Reuses src.train.get_dev_holdout_split (same function, same
    random_state) so the test rows here are exactly the rows no model
    was fit or tuned on — never re-split independently.
    """
    X_dev, X_holdout, y_dev, y_holdout = get_dev_holdout_split()
    return X_dev, X_holdout, y_dev, y_holdout


def load_final_models():
    models = {}
    for name in get_model_grids():
        path = config.MODELS_DIR / f"{name}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
    return models


def plot_roc_comparison(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 7))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title("ROC Curves — Held-out Test Set")
    ax.legend(fontsize=9, loc="lower right")
    fig.savefig(config.FIGURES_DIR / "06_roc_comparison.png")
    plt.close(fig)


def plot_pr_comparison(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 7))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.set_title("Precision-Recall Curves — Held-out Test Set")
    ax.legend(fontsize=9, loc="lower left")
    fig.savefig(config.FIGURES_DIR / "07_pr_comparison.png")
    plt.close(fig)


def plot_confusion_matrices(models, X_test, y_test):
    n = len(models)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.array(axes).flatten()
    for i, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, ax=axes[i], colorbar=False, cmap="Blues",
        )
        axes[i].set_title(name)
    for j in range(len(models), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Confusion Matrices — Held-out Test Set", y=1.02, fontsize=16)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "08_confusion_matrices.png")
    plt.close(fig)


def holdout_metrics_table(models, X_test, y_test):
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "f1": f1_score(y_test, y_pred),
            "brier_score": brier_score_loss(y_test, y_proba),
        })
    tbl = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    tbl.to_csv(config.TABLES_DIR / "holdout_test_metrics.csv", index=False)
    return tbl


def mcnemar_top_two(models, X_test, y_test, ranked_names):
    """
    McNemar's test compares the top-2 ranked models' disagreements on
    the SAME held-out samples: is one model right where the other is
    wrong, significantly more than the reverse? Appropriate here
    because both models are evaluated on identical test instances
    (paired, not independent, samples).
    """
    if len(ranked_names) < 2:
        return None
    m1_name, m2_name = ranked_names[0], ranked_names[1]
    m1, m2 = models[m1_name], models[m2_name]
    pred1 = m1.predict(X_test)
    pred2 = m2.predict(X_test)
    correct1 = (pred1 == y_test.values)
    correct2 = (pred2 == y_test.values)

    # 2x2 contingency table of correctness agreement
    both_correct = np.sum(correct1 & correct2)
    only1_correct = np.sum(correct1 & ~correct2)
    only2_correct = np.sum(~correct1 & correct2)
    both_wrong = np.sum(~correct1 & ~correct2)
    table = [[both_correct, only1_correct], [only2_correct, both_wrong]]

    result = mcnemar(table, exact=True)
    summary = {
        "model_1": m1_name, "model_2": m2_name,
        "only_model_1_correct": int(only1_correct),
        "only_model_2_correct": int(only2_correct),
        "statistic": float(result.statistic), "p_value": float(result.pvalue),
    }
    pd.DataFrame([summary]).to_csv(
        config.TABLES_DIR / "mcnemar_top2_test.csv", index=False,
    )
    return summary


def run():
    X_train, X_test, y_train, y_test = get_holdout_split()
    models = load_final_models()
    if not models:
        raise RuntimeError(
            "No final models found in results/models/. Run `python -m "
            "src.train` first (it refits final models on the full dataset)."
        )

    plot_roc_comparison(models, X_test, y_test)
    plot_pr_comparison(models, X_test, y_test)
    plot_confusion_matrices(models, X_test, y_test)
    tbl = holdout_metrics_table(models, X_test, y_test)
    mcnemar_summary = mcnemar_top_two(
        models, X_test, y_test, ranked_names=list(tbl["model"]),
    )

    print("=== Held-out Test Set Metrics ===")
    print(tbl.round(4).to_string(index=False))
    if mcnemar_summary:
        print("\n=== McNemar's Test: Top 2 Models ===")
        print(mcnemar_summary)
    return tbl, mcnemar_summary


if __name__ == "__main__":
    run()
