"""Shared helpers for tests that need a tiny trained model."""

import pandas as pd

from promptify.intervals import fit_interval
from promptify.modeling import build_models, make_inputs, predict_tokens


def fake_counter(text):
    """Pretend every word is one token."""
    return len(text.split())


def make_tiny_artifact():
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