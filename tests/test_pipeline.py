"""
Lightweight correctness tests — run with: pytest tests/

These are not exhaustive unit tests; they target the specific
correctness properties that matter most for a small-sample clinical
ML pipeline: no leakage, no silent NaNs reaching the model, and
deterministic, reproducible splits.
"""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocessing import build_preprocessor, get_X_y, load_clean_frame
from src.train import get_dev_holdout_split


def test_no_duplicate_rows_after_cleaning():
    df = load_clean_frame()
    assert df.duplicated().sum() == 0


def test_invalid_codes_recoded_to_nan():
    df = load_clean_frame()
    for col, bad_vals in config.KNOWN_INVALID_CODES.items():
        assert not df[col].isin(bad_vals).any(), (
            f"{col} still contains invalid codes {bad_vals} after cleaning"
        )


def test_preprocessor_output_has_no_nans():
    df = load_clean_frame()
    X, y = get_X_y(df)
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    assert not np.isnan(Xt).any(), "Preprocessor output contains NaNs"


def test_dev_holdout_split_is_disjoint_and_deterministic():
    X_dev1, X_holdout1, y_dev1, y_holdout1 = get_dev_holdout_split()
    X_dev2, X_holdout2, y_dev2, y_holdout2 = get_dev_holdout_split()

    # Determinism: same random_state -> identical split every call
    pd.testing.assert_frame_equal(X_dev1, X_dev2)
    pd.testing.assert_frame_equal(X_holdout1, X_holdout2)

    # Disjointness: no row index appears in both dev and holdout
    dev_idx = set(X_dev1.index)
    holdout_idx = set(X_holdout1.index)
    assert dev_idx.isdisjoint(holdout_idx)


def test_holdout_split_is_stratified():
    _, _, y_dev, y_holdout = get_dev_holdout_split()
    dev_rate = y_dev.mean()
    holdout_rate = y_holdout.mean()
    assert abs(dev_rate - holdout_rate) < 0.05, (
        f"Class balance differs too much between dev ({dev_rate:.3f}) "
        f"and holdout ({holdout_rate:.3f}) splits"
    )


def test_target_is_binary():
    df = load_clean_frame()
    assert set(df[config.TARGET].unique()) == {0, 1}


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
