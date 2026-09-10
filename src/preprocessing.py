"""
Preprocessing for the Heart Disease Classification project.

Design principle: every step that "learns" from data (imputation
statistics, one-hot categories, scaling parameters) lives inside an
sklearn Pipeline / ColumnTransformer so it is refit on each CV
training fold and never leaks information from validation/test data.
This is the single most common correctness bug in "graduate-level"
ML projects, so it is treated as a first-class design constraint here
rather than an afterthought.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_clean_frame() -> pd.DataFrame:
    """
    Load the raw CSV and apply ONLY deterministic, leakage-free cleaning:
    - drop exact duplicate rows
    - recode documented invalid categorical codes (config.KNOWN_INVALID_CODES)
      to NaN, so they are handled by the imputer inside the CV loop
      instead of being dropped or hand-fixed globally.

    No scaling, encoding, or imputation happens here — that is left to
    the sklearn Pipeline built by `build_preprocessor` so it is fit
    per-fold.
    """
    df = pd.read_csv(config.DATA_RAW)
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_after = len(df)
    if n_before != n_after:
        print(f"[preprocessing] Dropped {n_before - n_after} duplicate row(s).")

    for col, bad_vals in config.KNOWN_INVALID_CODES.items():
        mask = df[col].isin(bad_vals)
        if mask.any():
            print(f"[preprocessing] Recoding {mask.sum()} invalid value(s) "
                  f"in '{col}' ({bad_vals}) to NaN for imputation.")
            df.loc[mask, col] = np.nan

    return df


def get_X_y(df: pd.DataFrame):
    X = df[config.ALL_FEATURES].copy()
    y = df[config.TARGET].copy()
    return X, y


def build_preprocessor(scale_ordinal: bool = False) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - median-imputes + standard-scales continuous features
      - most-frequent-imputes + passes through binary features
      - most-frequent-imputes + one-hot-encodes nominal features
      - most-frequent-imputes ordinal features, optionally scaled
        (kept as ordered integers by default, since tree models handle
        this natively and linear models benefit from the monotonic
        assumption being explicit rather than one-hot fragmented)

    Returned as an *unfit* transformer — callers fit it inside a
    cross-validation loop (e.g. via sklearn.pipeline.Pipeline) so
    statistics never leak across folds.
    """
    continuous_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    binary_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])

    nominal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])

    ordinal_steps = [("impute", SimpleImputer(strategy="most_frequent"))]
    if scale_ordinal:
        ordinal_steps.append(("scale", StandardScaler()))
    ordinal_pipe = Pipeline(ordinal_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, config.CONTINUOUS_FEATURES),
            ("binary", binary_pipe, config.BINARY_FEATURES),
            ("nominal", nominal_pipe, config.NOMINAL_FEATURES),
            ("ordinal", ordinal_pipe, config.ORDINAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_output_feature_names(preprocessor: ColumnTransformer) -> list:
    """Must be called AFTER the preprocessor has been fit."""
    return list(preprocessor.get_feature_names_out())


if __name__ == "__main__":
    df = load_clean_frame()
    X, y = get_X_y(df)
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    names = get_output_feature_names(pre)
    print(f"Input shape: {X.shape} -> Transformed shape: {Xt.shape}")
    print(f"Output features ({len(names)}): {names}")
