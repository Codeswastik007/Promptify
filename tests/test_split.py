"""Tests for promptify.split."""

import pandas as pd

from promptify.split import add_split_column


def make_df(n_rows=100):
    return pd.DataFrame({"prompt": [f"prompt {i}" for i in range(n_rows)]})


def test_split_sizes_are_70_15_15():
    result = add_split_column(make_df(100))
    counts = result["split"].value_counts()

    assert counts["train"] == 70
    assert counts["val"] == 15
    assert counts["test"] == 15


def test_same_seed_gives_same_split_and_different_seed_does_not():
    df = make_df(100)
    first = add_split_column(df, seed=1)["split"]
    again = add_split_column(df, seed=1)["split"]
    other = add_split_column(df, seed=2)["split"]

    assert list(first) == list(again)
    assert list(first) != list(other)


def test_original_table_is_not_changed():
    df = make_df(10)
    add_split_column(df)

    assert "split" not in df.columns