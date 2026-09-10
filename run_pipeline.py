"""
Single entry point to reproduce the full analysis end-to-end:
EDA -> nested CV model comparison -> final model fitting ->
holdout evaluation -> SHAP interpretability.

Usage:
    python run_pipeline.py

Runtime: ~5-7 minutes on a single CPU core (nested CV dominates;
see README.md "Reproducing results" for how to trade off runtime vs.
thoroughness by editing src/config.py's N_OUTER_FOLDS / N_REPEATS).
"""

import time

from src import eda, evaluate, interpret, train


def main():
    t0 = time.time()

    print("\n" + "=" * 70)
    print("STEP 1/4 — Exploratory Data Analysis")
    print("=" * 70)
    eda.run()

    print("\n" + "=" * 70)
    print("STEP 2/4 — Nested Cross-Validation Model Comparison & Training")
    print("=" * 70)
    results_df, hyperparam_log = train.run_all_models()
    summary = train.summarize_results(results_df)
    print(summary[["roc_auc_mean", "roc_auc_std", "accuracy_mean", "f1_mean"]]
          .round(4).to_string())

    X, _, y, _ = train.get_dev_holdout_split()
    grids = train.get_model_grids()
    train.fit_final_models(X, y, grids, hyperparam_log)

    print("\n" + "=" * 70)
    print("STEP 3/4 — Held-out Test Set Evaluation")
    print("=" * 70)
    evaluate.run()

    print("\n" + "=" * 70)
    print("STEP 4/4 — SHAP Interpretability")
    print("=" * 70)
    interpret.run()

    elapsed = time.time() - t0
    print(f"\nPipeline complete in {elapsed / 60:.1f} minutes. "
          f"See results/figures/ and results/tables/ for all outputs.")


if __name__ == "__main__":
    main()
