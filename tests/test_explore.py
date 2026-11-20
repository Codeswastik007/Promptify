"""Tests for the number-crunching helpers in promptify.explore."""

import pandas as pd

from promptify.explore import baseline_mae, model_median_table


def test_baseline_mae_uses_the_median():
    # median is 2.5, so the errors are 1.5, 0.5, 0.5, 7.5 and their average is 2.5
    values = pd.Series([1, 2, 3, 10])
    assert baseline_mae(values) == 2.5


def test_model_median_table_drops_small_models_and_sorts_by_median():
    df = pd.DataFrame(
        {
            "model": ["b", "b", "b", "a", "a", "a", "c"],
            "response_tokens": [100, 200, 300, 10, 20, 30, 5],
        }
    )
    table = model_median_table(df, min_rows=3)

    assert list(table.index) == ["a", "b"]  # "c" has too few rows
    assert list(table["median"]) == [20, 200]