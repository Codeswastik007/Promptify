"""Turn a single prediction into a range, and check that the range is honest."""

import numpy as np


def fit_interval(y_true, y_pred, coverage=0.8):
    """Learn how wide the range must be.

    Use predictions for rows the model was NOT trained on. We look at how far
    off the model was on a log scale, and keep the middle `coverage` share of
    those misses. Returns (low_shift, high_shift).
    """
    misses = np.log1p(np.asarray(y_true, dtype=float)) - np.log1p(
        np.asarray(y_pred, dtype=float)
    )
    tail = (1 - coverage) / 2
    low_shift, high_shift = np.quantile(misses, [tail, 1 - tail])
    return float(low_shift), float(high_shift)


def apply_interval(y_pred, shifts):
    """Turn predictions into (low, high) ranges using the learned shifts."""
    log_pred = np.log1p(np.asarray(y_pred, dtype=float))
    low = np.expm1(log_pred + shifts[0])
    high = np.expm1(log_pred + shifts[1])
    return np.clip(low, 0, None), np.clip(high, 0, None)


def interval_coverage(y_true, low, high):
    """Share of real values that fall inside their range (between 0 and 1)."""
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean((y_true >= low) & (y_true <= high)))