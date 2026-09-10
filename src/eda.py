"""
Exploratory Data Analysis for the Heart Disease Classification project.

Produces a data-quality audit and a set of publication-quality figures
saved to results/figures/. Run as a script: `python -m src.eda`
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk", font_scale=0.75)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

PALETTE = {0: "#4C72B0", 1: "#C44E52"}


def load_raw() -> pd.DataFrame:
    return pd.read_csv(config.DATA_RAW)


def audit_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Return a structured audit table: nulls, duplicates, invalid codes."""
    n_dupes = df.duplicated().sum()
    rows = [{"check": "duplicate_rows", "count": int(n_dupes)}]
    for col, bad_vals in config.KNOWN_INVALID_CODES.items():
        n_bad = df[col].isin(bad_vals).sum()
        rows.append({"check": f"invalid_code_{col}={bad_vals}", "count": int(n_bad)})
    for col in df.columns:
        n_null = df[col].isnull().sum()
        if n_null:
            rows.append({"check": f"null_{col}", "count": int(n_null)})
    audit = pd.DataFrame(rows)
    audit.to_csv(config.TABLES_DIR / "data_quality_audit.csv", index=False)
    return audit


def plot_class_balance(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[config.TARGET].value_counts().sort_index()
    bars = ax.bar(["No disease (0)", "Disease (1)"], counts.values,
                   color=[PALETTE[0], PALETTE[1]])
    for b, c in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, c + 2, str(c), ha="center", fontweight="bold")
    ax.set_title("Class Balance")
    ax.set_ylabel("Count")
    fig.savefig(config.FIGURES_DIR / "01_class_balance.png")
    plt.close(fig)


def plot_continuous_distributions(df: pd.DataFrame):
    feats = config.CONTINUOUS_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for i, col in enumerate(feats):
        sns.kdeplot(data=df, x=col, hue=config.TARGET, fill=True, alpha=0.4,
                    common_norm=False, palette=PALETTE, ax=axes[i], legend=(i == 0))
        axes[i].set_title(col)
    for j in range(len(feats), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Continuous Feature Distributions by Class", y=1.02, fontsize=16)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "02_continuous_distributions.png")
    plt.close(fig)


def plot_categorical_distributions(df: pd.DataFrame):
    feats = config.NOMINAL_FEATURES + config.BINARY_FEATURES + config.ORDINAL_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for i, col in enumerate(feats):
        ct = pd.crosstab(df[col], df[config.TARGET], normalize="index")
        ct.plot(kind="bar", stacked=True, ax=axes[i],
                color=[PALETTE[0], PALETTE[1]], legend=False)
        axes[i].set_title(col)
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=0)
    for j in range(len(feats), len(axes)):
        axes[j].axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[k]) for k in [0, 1]]
    fig.legend(handles, ["No disease", "Disease"], loc="upper right")
    fig.suptitle("Categorical Feature Proportions by Class", y=1.02, fontsize=16)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "03_categorical_distributions.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[config.ALL_FEATURES + [config.TARGET]].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Spearman Correlation Matrix")
    fig.savefig(config.FIGURES_DIR / "04_correlation_heatmap.png")
    plt.close(fig)


def plot_boxplots_vs_target(df: pd.DataFrame):
    feats = config.CONTINUOUS_FEATURES
    fig, axes = plt.subplots(1, len(feats), figsize=(20, 4))
    for i, col in enumerate(feats):
        sns.boxplot(data=df, x=config.TARGET, y=col, ax=axes[i],
                    palette=[PALETTE[0], PALETTE[1]])
        axes[i].set_xlabel("target")
    fig.suptitle("Continuous Features vs. Target (outlier inspection)", y=1.05)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "05_boxplots_outliers.png")
    plt.close(fig)


def run():
    df = load_raw()
    audit = audit_data_quality(df)
    plot_class_balance(df)
    plot_continuous_distributions(df)
    plot_categorical_distributions(df)
    plot_correlation_heatmap(df)
    plot_boxplots_vs_target(df)

    print("=== Data Quality Audit ===")
    print(audit.to_string(index=False))
    print(f"\nShape: {df.shape}")
    print(f"Class balance:\n{df[config.TARGET].value_counts(normalize=True)}")
    print(f"\nFigures written to {config.FIGURES_DIR}")
    return df, audit


if __name__ == "__main__":
    run()
