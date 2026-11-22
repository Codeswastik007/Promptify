"""Tests for promptify.predict. A tiny model and a fake counter are used."""

import pandas as pd
import pytest

from promptify.intervals import fit_interval
from promptify.modeling import build_models, make_inputs, predict_tokens
from promptify.predict import estimate_cost, format_report, predict_output


def fake_counter(text):
    """Pretend every word is one token."""
    return len(text.split())


def make_artifact():
    """Train a tiny ridge model on made-up data and package it like export_model does."""
    prompts = [
        "write a long story about dogs",
        "what is the capital of france",
        "write an essay about the sea",
        "what is two plus two",
    ]
    tokens = [300, 10, 280, 8]
    df = pd.DataFrame(
        {
            "prompt": [prompts[i % 4] for i in range(60)],
            "model": ["bot-a" if i % 2 == 0 else "bot-b" for i in range(60)],
            "prompt_tokens": [6 + i % 4 for i in range(60)],
            "response_tokens": [tokens[i % 4] + i % 7 for i in range(60)],
        }
    )
    model = build_models()["ridge"].fit(make_inputs(df), df["response_tokens"])
    shifts = fit_interval(df["response_tokens"], predict_tokens(model, make_inputs(df)), 0.8)
    return {
        "model": model,
        "interval_shifts": shifts,
        "interval_coverage": 0.8,
        "known_chatbots": ["bot-a", "bot-b"],
        "likely_cutoff_tokens": 450,
    }


ARTIFACT = make_artifact()


def predict(prompt, chatbot="bot-a"):
    return predict_output(prompt, chatbot, artifact=ARTIFACT, count_fn=fake_counter)


def test_story_prompt_is_predicted_longer_than_a_quick_question():
    story = predict("write a long story about dogs")
    question = predict("what is the capital of france")

    assert story["output_tokens"] > question["output_tokens"]


def test_prediction_is_consistent():
    result = predict("write an essay about the sea")

    assert result["output_low"] <= result["output_tokens"] <= result["output_high"]
    assert result["prompt_tokens"] == 6
    assert result["total_tokens"] == result["prompt_tokens"] + result["output_tokens"]
    assert result["chatbot_known"] is True


def test_unknown_chatbot_still_gets_a_prediction():
    result = predict("write an essay about the sea", chatbot="some-new-bot")

    assert result["chatbot_known"] is False
    assert result["output_tokens"] >= 0


def test_empty_prompt_is_rejected():
    with pytest.raises(ValueError):
        predict("   ")


def test_estimate_cost_uses_prices_per_million_tokens():
    prediction = {"prompt_tokens": 1000, "output_tokens": 2000, "output_low": 1000, "output_high": 4000}
    cost = estimate_cost(prediction, price_in_per_million=2.0, price_out_per_million=10.0)

    assert abs(cost["cost"] - (0.002 + 0.02)) < 1e-12
    assert abs(cost["cost_low"] - (0.002 + 0.01)) < 1e-12
    assert abs(cost["cost_high"] - (0.002 + 0.04)) < 1e-12


def test_report_mentions_the_key_numbers_and_warnings():
    prediction = predict("write an essay about the sea", chatbot="some-new-bot")
    prediction["high_end_near_cutoff"] = True
    report = format_report(prediction)

    assert "Predicted answer" in report
    assert "was not in the training data" in report
    assert "cut off" in report