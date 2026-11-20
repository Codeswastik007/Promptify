"""Tests for promptify.prepare. A fake counter is used, so no internet is needed."""

import pandas as pd

from promptify.prepare import add_token_counts


def fake_counter(text):
    """Pretend every word is one token."""
    return len(text.split())


def test_add_token_counts_adds_both_columns():
    df = pd.DataFrame(
        {"prompt": ["hello world", "one"], "response": ["a b c d", "x y"]}
    )
    result = add_token_counts(df, count_fn=fake_counter)

    assert list(result["prompt_tokens"]) == [2, 1]
    assert list(result["response_tokens"]) == [4, 2]


def test_add_token_counts_does_not_change_the_original_table():
    df = pd.DataFrame({"prompt": ["hi"], "response": ["hello"]})
    add_token_counts(df, count_fn=fake_counter)

    assert "prompt_tokens" not in df.columns