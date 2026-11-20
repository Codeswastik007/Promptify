"""Tests for promptify.diagnose."""

import pandas as pd

from promptify.diagnose import length_bin_counts


def test_length_bin_counts_puts_values_in_the_right_ranges():
    values = pd.Series([1, 49, 50, 799, 800, 5000])
    counts = length_bin_counts(values)

    assert counts["0-49"] == 2
    assert counts["50-99"] == 1
    assert counts["750-799"] == 1
    assert counts["800+"] == 2
    assert counts.sum() == len(values)