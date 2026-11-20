"""Tests for promptify.features."""

import pandas as pd

from promptify.features import (
    FEATURE_NAMES,
    build_features,
    extract_features,
    requested_count,
)


def test_greeting_is_detected():
    assert extract_features("hi")["is_greeting"] == 1
    assert extract_features("Hello there!")["is_greeting"] == 1
    assert extract_features("Hi, can you explain how photosynthesis works?")["is_greeting"] == 0


def test_word_count_request_is_found():
    features = extract_features("Write a 500 word essay about dogs")
    assert features["req_words"] == 500
    assert features["req_items"] == 0
    assert features["kw_write"] == 1
    assert features["kw_long_form"] == 1


def test_item_count_request_is_found_in_digits_and_words():
    assert requested_count("Give me 5 ideas for a party") == (0, 5)
    assert requested_count("Give me three bullet points") == (0, 3)
    assert requested_count("Write a 200-word summary") == (200, 0)
    assert requested_count("What is the capital of France?") == (0, 0)


def test_length_cues_are_found():
    short = extract_features("Answer yes or no: is the sky blue?")
    assert short["kw_short_cue"] == 1
    assert short["n_question_marks"] == 1

    long = extract_features("Explain in detail how rain forms")
    assert long["kw_long_cue"] == 1
    assert long["kw_explain"] == 1


def test_code_block_and_line_count():
    features = extract_features("```python\nprint(1)\n```")
    assert features["has_code_block"] == 1
    assert features["n_lines"] == 3


def test_question_word_start():
    assert extract_features("How do I bake bread?")["starts_with_question_word"] == 1
    assert extract_features("Bake some bread")["starts_with_question_word"] == 0


def test_empty_prompt_does_not_crash():
    features = extract_features("")
    assert features["n_words"] == 0
    assert features["n_lines"] == 1


def test_build_features_has_one_row_per_prompt_and_fixed_columns():
    df = pd.DataFrame({"prompt": ["hi", "Write a story"]}, index=[10, 20])
    features = build_features(df)

    assert list(features.index) == [10, 20]
    assert list(features.columns) == FEATURE_NAMES