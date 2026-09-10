"""
Model interpretability via SHAP (SHapley Additive exPlanations).

We interpret the best tree-based model (chosen by nested-CV ROC-AUC)
with TreeExplainer for exact, fast Shapley values, and provide a
model-agnostic KernelExplainer path for the best non-tree model as a
secondary sanity check that both approaches agree on the dominant
clinical predictors.
"""

import warnings

import joblib
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config
from src.preprocessing import get_X_y, load_clean_frame
from src.train import get_dev_holdout_split

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

TREE_MODELS = {"random_forest", "gradient_boosting", "xgboost"}


def _transform_for_shap(pipe, X):
    """Apply only the fitted preprocessor, returning a DataFrame with
    readable output feature names (needed since SHAP explains the
    post-encoding feature space, not the raw columns)."""
    pre = pipe.named_steps["pre"]
    Xt = pre.transform(X)
    names = pre.get_feature_names_out()
    return pd.DataFrame(Xt, columns=names, index=X.index)


def explain_tree_model(model_name: str):
    path = config.MODELS_DIR / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run src.train first.")
    pipe = joblib.load(path)

    X_dev, X_holdout, y_dev, y_holdout = get_dev_holdout_split()
    X_all = pd.concat([X_dev, X_holdout])
    Xt_all = _transform_for_shap(pipe, X_all)

    clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(Xt_all)

    # Handle both (n,features) and (n,features,classes) output shapes
    # across sklearn / xgboost SHAP versions.
    if isinstance(shap_values, list):
        sv = shap_values[1]  # class 1 = disease
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    # Summary (beeswarm) plot
    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(sv, Xt_all, show=False, plot_size=None)
    fig.suptitle(f"SHAP Summary — {model_name}", y=1.02)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "09_shap_summary_beeswarm.png")
    plt.close(fig)

    # Mean |SHAP| bar plot
    mean_abs = np.abs(sv).mean(axis=0)
    importance = (
        pd.Series(mean_abs, index=Xt_all.columns)
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    importance.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Global Feature Importance (SHAP) — {model_name}")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "10_shap_feature_importance.png")
    plt.close(fig)

    importance.sort_values(ascending=False).to_csv(
        config.TABLES_DIR / "shap_feature_importance.csv",
        header=["mean_abs_shap"],
    )

    # Dependence plots for the top 4 features
    top_feats = importance.sort_values(ascending=False).index[:4]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for i, feat in enumerate(top_feats):
        shap.dependence_plot(
            feat, sv, Xt_all, ax=axes[i], show=False, interaction_index=None,
        )
        axes[i].set_title(feat)
    fig.suptitle(f"SHAP Dependence Plots (Top 4 Features) — {model_name}", y=1.05)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "11_shap_dependence_top4.png")
    plt.close(fig)

    return importance


def pick_best_tree_model(summary_csv_path):
    summary = pd.read_csv(summary_csv_path, index_col=0)
    tree_rows = summary[summary.index.isin(TREE_MODELS)]
    if tree_rows.empty:
        raise ValueError("No tree-based model found in nested CV summary.")
    best = tree_rows["roc_auc_mean"].idxmax()
    return best


def explain_linear_model(model_name: str = "logistic_regression"):
    """
    Secondary, model-agnostic-in-spirit sanity check: explain the
    linear model with SHAP's exact LinearExplainer (appropriate here
    since the model literally is linear in the transformed feature
    space — no approximation needed, unlike KernelExplainer). We
    compare its top features against the tree model's SHAP ranking to
    see whether both model families agree on the dominant predictors,
    which is reassuring evidence the signal is real rather than an
    artifact of one model's inductive bias.
    """
    path = config.MODELS_DIR / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run src.train first.")
    pipe = joblib.load(path)

    X_dev, X_holdout, y_dev, y_holdout = get_dev_holdout_split()
    X_all = pd.concat([X_dev, X_holdout])
    Xt_all = _transform_for_shap(pipe, X_all)

    clf = pipe.named_steps["clf"]
    explainer = shap.LinearExplainer(clf, Xt_all)
    sv = explainer.shap_values(Xt_all)

    mean_abs = np.abs(sv).mean(axis=0)
    importance = (
        pd.Series(mean_abs, index=Xt_all.columns)
        .sort_values(ascending=False)
    )
    importance.to_csv(
        config.TABLES_DIR / "shap_feature_importance_logreg.csv",
        header=["mean_abs_shap"],
    )
    return importance


def compare_tree_vs_linear_rankings(tree_importance, linear_importance, top_k=8):
    """Jaccard overlap between the top-k features of two independent
    model families' SHAP rankings — a simple robustness check."""
    top_tree = set(tree_importance.sort_values(ascending=False).index[:top_k])
    top_linear = set(linear_importance.index[:top_k])
    overlap = top_tree & top_linear
    jaccard = len(overlap) / len(top_tree | top_linear)
    result = {
        "top_k": top_k,
        "tree_only": sorted(top_tree - top_linear),
        "linear_only": sorted(top_linear - top_tree),
        "agreed": sorted(overlap),
        "jaccard_similarity": round(jaccard, 3),
    }
    with open(config.TABLES_DIR / "shap_cross_model_agreement.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def run():
    summary_path = config.TABLES_DIR / "model_comparison_summary.csv"
    best_tree = pick_best_tree_model(summary_path)
    print(f"[interpret] Explaining best tree-based model: {best_tree}")
    tree_importance = explain_tree_model(best_tree)
    print("\n=== Top 10 Features by Mean |SHAP| (tree model) ===")
    print(tree_importance.sort_values(ascending=False).head(10).round(4).to_string())

    print("\n[interpret] Explaining logistic_regression (exact LinearExplainer)")
    linear_importance = explain_linear_model("logistic_regression")
    print("\n=== Top 10 Features by Mean |SHAP| (logistic regression) ===")
    print(linear_importance.head(10).round(4).to_string())

    agreement = compare_tree_vs_linear_rankings(tree_importance, linear_importance)
    print(f"\n=== Cross-model top-8 feature agreement (Jaccard) ==="
          f"\n{agreement['jaccard_similarity']} — agreed on: {agreement['agreed']}")

    return best_tree, tree_importance, linear_importance, agreement


if __name__ == "__main__":
    run()
