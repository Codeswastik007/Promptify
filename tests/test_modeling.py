"""Tests for promptify.modeling. They use a tiny made-up dataset."""

import numpy as np
import pandas as pd

from promptify.features import FEATURE_NAMES
from promptify.modeling import (
    NUMBER_COLUMNS,
    build_models,
    evaluate,
    make_inputs,
    predict_tokens,
)


def make_tiny_dataset():
    """60 prompts: 'write' prompts get long answers, 'what is' prompts get short ones."""
    prompts = [
        "write a long story about dogs",
        "what is the capital of france",
        "write an essay about the sea",
        "what is two plus two",
    ]
    tokens = [300, 10, 280, 8]
    rows = []
    for i in range(60):
        rows.append(
            {
                "prompt": prompts[i % 4],
                "model": "bot-a" if i % 2 == 0 else "bot-b",
                "prompt_tokens": 6 + i % 4,
                "response_tokens": tokens[i % 4] + i % 7,
            }
        )
    return pd.DataFrame(rows)


def test_make_inputs_has_text_chatbot_and_all_number_columns():
    df = make_tiny_dataset()
    inputs = make_inputs(df)

    assert list(inputs.columns) == ["prompt", "model", "prompt_tokens"] + FEATURE_NAMES
    assert set(NUMBER_COLUMNS) <= set(inputs.columns)
    assert len(inputs) == len(df)


def test_every_model_can_train_and_predict_without_negative_values():
    df = make_tiny_dataset()
    inputs = make_inputs(df)

    for name, model in build_models().items():
        model.fit(inputs, df["response_tokens"])
        predictions = predict_tokens(model, inputs)

        assert len(predictions) == len(df), name
        assert np.all(np.isfinite(predictions)), name
        assert np.all(predictions >= 0), name


def test_text_models_beat_the_baseline_on_an_easy_dataset():
    df = make_tiny_dataset()
    inputs = make_inputs(df)
    scores = {}

    for name, model in build_models().items():
        model.fit(inputs, df["response_tokens"])
        scores[name] = evaluate(df["response_tokens"], predict_tokens(model, inputs))["mae"]

    baseline = scores["baseline (median)"]
    assert scores["ridge"] < baseline
    assert scores["xgboost"] < baseline


def test_evaluate_computes_the_scores():
    scores = evaluate([10, 20, 30], [12, 18, 33])

    assert scores["mae"] == (2 + 2 + 3) / 3
    assert scores["median_abs_error"] == 2
    assert scores["spearman"] == 1.0


def test_evaluate_handles_a_model_that_always_guesses_the_same_number():
    scores = evaluate([10, 20, 30], [20, 20, 20])

    assert np.isnan(scores["spearman"])