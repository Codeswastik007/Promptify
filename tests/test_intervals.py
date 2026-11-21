"""Tests for promptify.intervals."""

import numpy as np

from promptify.intervals import apply_interval, fit_interval, interval_coverage


def make_noisy_predictions(n_rows=2000):
    """Predictions that are always 100, while the real values scatter around 100."""
    rng = np.random.default_rng(0)
    predictions = np.full(n_rows, 100.0)
    actual = 100 * np.exp(rng.normal(0, 0.5, n_rows))
    return actual, predictions


def test_range_contains_about_the_requested_share_of_values():
    actual, predictions = make_noisy_predictions()
    shifts = fit_interval(actual, predictions, coverage=0.8)
    low, high = apply_interval(predictions, shifts)

    assert abs(interval_coverage(actual, low, high) - 0.8) < 0.02


def test_range_is_ordered_and_never_negative():
    actual, predictions = make_noisy_predictions()
    shifts = fit_interval(actual, predictions, coverage=0.9)
    low, high = apply_interval(predictions, shifts)

    assert np.all(low < high)
    assert np.all(low >= 0)


def test_low_end_is_clipped_at_zero():
    low, high = apply_interval([0.0], (-1.0, 1.0))

    assert low[0] == 0
    assert high[0] > 0


def test_interval_coverage_counts_values_inside_the_range():
    actual = [5, 15, 25, 35]
    low = [0, 0, 0, 0]
    high = [10, 20, 30, 30]

    assert interval_coverage(actual, low, high) == 0.75