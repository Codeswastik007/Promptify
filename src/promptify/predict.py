"""Predict how many tokens the answer to a prompt will use."""

import argparse
from functools import lru_cache

import joblib
import pandas as pd

from promptify.config import DEFAULT_CONTEXT_WINDOW, MODEL_PATH
from promptify.intervals import apply_interval
from promptify.modeling import make_inputs, predict_tokens
from promptify.tokens import context_usage_percent, count_tokens

UNKNOWN_CHATBOT = "unknown"


@lru_cache(maxsize=None)
def load_artifact(path=MODEL_PATH):
    """Load the saved model once and reuse it."""
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model at {path}. Run `python -m promptify.export_model` first."
        )
    return joblib.load(path)


def predict_output(prompt, chatbot=UNKNOWN_CHATBOT, artifact=None, count_fn=count_tokens):
    """Predict the answer length for `prompt`.

    Returns a dictionary with the prompt's token count, the predicted answer
    length with a likely range, the total, and how much of the context window
    the total would use. `artifact` and `count_fn` can be replaced in tests.
    """
    if not prompt or not prompt.strip():
        raise ValueError("The prompt is empty.")
    if artifact is None:
        artifact = load_artifact()

    prompt_tokens = count_fn(prompt)
    row = pd.DataFrame(
        {"prompt": [prompt], "model": [chatbot], "prompt_tokens": [prompt_tokens]}
    )
    predicted = float(predict_tokens(artifact["model"], make_inputs(row))[0])
    low, high = apply_interval([predicted], artifact["interval_shifts"])

    output_tokens = round(predicted)
    output_high = round(float(high[0]))
    total_tokens = prompt_tokens + output_tokens

    return {
        "chatbot": chatbot,
        "chatbot_known": chatbot in artifact["known_chatbots"],
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "output_low": round(float(low[0])),
        "output_high": output_high,
        "range_coverage": artifact["interval_coverage"],
        "total_tokens": total_tokens,
        "context_used_percent": context_usage_percent(total_tokens),
        "high_end_near_cutoff": output_high >= artifact["likely_cutoff_tokens"],
    }


def estimate_cost(prediction, price_in_per_million, price_out_per_million):
    """Estimate the cost of one call. Prices are per million tokens, in any currency."""
    input_cost = prediction["prompt_tokens"] * price_in_per_million / 1_000_000
    per_output_token = price_out_per_million / 1_000_000
    return {
        "cost": input_cost + prediction["output_tokens"] * per_output_token,
        "cost_low": input_cost + prediction["output_low"] * per_output_token,
        "cost_high": input_cost + prediction["output_high"] * per_output_token,
    }


def format_report(prediction, cost=None):
    """Turn a prediction into a short text report."""
    n_prompt = prediction["prompt_tokens"]
    lines = [
        f"Prompt: {n_prompt} token{'' if n_prompt == 1 else 's'}",
        (
            f"Predicted answer: about {prediction['output_tokens']} tokens "
            f"(usually between {prediction['output_low']} and {prediction['output_high']}, "
            f"{prediction['range_coverage']:.0%} of the time)"
        ),
        (
            f"Total: about {prediction['total_tokens']} tokens, "
            f"{prediction['context_used_percent']:.2f}% of a {DEFAULT_CONTEXT_WINDOW:,}-token context window"
        ),
    ]
    if cost is not None:
        lines.append(
            f"Estimated cost: {cost['cost']:.5f} "
            f"(range {cost['cost_low']:.5f} to {cost['cost_high']:.5f})"
        )
    if not prediction["chatbot_known"]:
        lines.append(
            f"Note: '{prediction['chatbot']}' was not in the training data, "
            "so this is a guess for an average chatbot."
        )
    if prediction["high_end_near_cutoff"]:
        lines.append(
            "Note: the top of the range reaches the length where the training answers were "
            "cut off, so the real answer could be longer."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Predict the answer length for a prompt.")
    parser.add_argument("prompt", help="The prompt text, in quotes.")
    parser.add_argument("--chatbot", default=UNKNOWN_CHATBOT, help="Which chatbot will answer.")
    parser.add_argument("--price-in", type=float, help="Price per million input tokens.")
    parser.add_argument("--price-out", type=float, help="Price per million output tokens.")
    args = parser.parse_args()

    prediction = predict_output(args.prompt, args.chatbot)

    cost = None
    if args.price_in is not None and args.price_out is not None:
        cost = estimate_cost(prediction, args.price_in, args.price_out)

    print(format_report(prediction, cost))


if __name__ == "__main__":
    main()