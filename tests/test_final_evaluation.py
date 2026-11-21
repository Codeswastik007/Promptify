"""Tests for the helper functions in promptify.final_evaluation."""

import numpy as np
import pandas as pd

from promptify.final_evaluation import (
    chatbot_median_predictions,
    hide_chatbot,
    length_bucket_table,
    per_chatbot_table,
)


def test_chatbot_median_predictions_use_each_chatbots_median():
    train = pd.DataFrame(
        {
            "model": ["bot-a"] * 3 + ["bot-b"] * 3,
            "response_tokens": [10, 20, 30, 100, 200, 300],
        }
    )
    other = pd.DataFrame({"model": ["bot-a", "bot-b", "bot-new"]})

    predictions = chatbot_median_predictions(train, other)

    # the unknown chatbot gets the overall median: (30 + 100) / 2 = 65
    assert list(predictions) == [20, 200, 65]


def test_hide_chatbot_only_changes_the_chatbot_column():
    inputs = pd.DataFrame({"prompt": ["a", "b"], "model": ["bot-a", "bot-b"]})
    hidden = hide_chatbot(inputs)

    assert set(hidden["model"]) == {"unknown"}
    assert list(hidden["prompt"]) == ["a", "b"]
    assert list(inputs["model"]) == ["bot-a", "bot-b"]  # original untouched


def test_per_chatbot_table_compares_model_with_baseline():
    test = pd.DataFrame(
        {"model": ["a", "a", "b"], "response_tokens": [10, 20, 30]}
    )
    predicted = np.array([12, 18, 30])
    chatbot_baseline = np.array([15, 15, 15])
    low = np.array([5, 10, 25])
    high = np.array([15, 25, 35])

    table = per_chatbot_table(test, predicted, chatbot_baseline, low, high, top=1)

    assert list(table.index) == ["a"]  # the chatbot with the most rows
    assert table.loc["a", "rows"] == 2
    assert table.loc["a", "chatbot_median_mae"] == 5
    assert table.loc["a", "model_mae"] == 2
    assert abs(table.loc["a", "better_pct"] - 60) < 1e-9
    assert table.loc["a", "range_coverage"] == 100


def test_length_bucket_table_groups_by_real_length():
    actual = [50, 150, 350, 500]
    predicted = [60, 140, 300, 400]

    table = length_bucket_table(actual, predicted)

    assert list(table["rows"]) == [1, 1, 1, 1]
    assert table.loc["450+", "mean_predicted"] == 400