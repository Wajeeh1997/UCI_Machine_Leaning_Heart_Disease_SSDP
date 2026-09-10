"""
Command-line inference demo: load the final trained model and predict
on a single patient's feature values.

Example:
    python predict.py --model logistic_regression \\
        --age 63 --sex 1 --cp 3 --trestbps 145 --chol 233 --fbs 1 \\
        --restecg 0 --thalach 150 --exang 0 --oldpeak 2.3 --slope 0 \\
        --ca 0 --thal 1

Note: this is a portfolio/demo utility, not a validated clinical
decision-support tool. See the README's "Limitations & Ethical
Considerations" section before drawing any conclusions from its output.
"""

import argparse

import joblib
import pandas as pd

from src import config


def build_arg_parser():
    p = argparse.ArgumentParser(description="Predict heart disease risk for one patient.")
    p.add_argument("--model", default="logistic_regression",
                    choices=["logistic_regression", "svm_rbf", "knn",
                             "random_forest", "gradient_boosting", "xgboost"],
                    help="Which trained model to use (default: logistic_regression, "
                         "the best-performing model in nested CV).")
    for feat in config.ALL_FEATURES:
        p.add_argument(f"--{feat}", type=float, required=True,
                        help=config.COLUMN_DESCRIPTIONS.get(feat, feat))
    return p


def main():
    args = build_arg_parser().parse_args()
    model_path = config.MODELS_DIR / f"{args.model}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Run `python run_pipeline.py` "
            f"(or `python -m src.train`) first to produce trained models."
        )
    pipe = joblib.load(model_path)

    row = {feat: getattr(args, feat) for feat in config.ALL_FEATURES}
    X = pd.DataFrame([row])[config.ALL_FEATURES]

    pred = pipe.predict(X)[0]
    proba = pipe.predict_proba(X)[0, 1]

    print(f"\nModel: {args.model}")
    print(f"Predicted class: {'Disease present' if pred == 1 else 'No disease'} ({pred})")
    print(f"Predicted probability of disease: {proba:.3f}")
    print("\n(Demo utility — not a validated clinical decision-support tool.)")


if __name__ == "__main__":
    main()
