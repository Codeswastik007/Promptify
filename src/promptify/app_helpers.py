"""Small helpers for the web app. They do not use Streamlit, so they can be tested."""

import html

import pandas as pd
from matplotlib.figure import Figure

from promptify.predict import UNKNOWN_CHATBOT, estimate_cost

OTHER_CHATBOT_LABEL = "Other / not listed"


def chatbot_choices(artifact):
    """The names shown in the chatbot dropdown. 'Other' comes first, so it is the default."""
    return [OTHER_CHATBOT_LABEL] + sorted(artifact["known_chatbots"])


def chatbot_from_label(label):
    """Turn a dropdown choice into the chatbot name the model understands."""
    return UNKNOWN_CHATBOT if label == OTHER_CHATBOT_LABEL else label


def make_range_chart(prediction, cutoff):
    """Draw the predicted answer length and its likely range on a number line."""
    low = prediction["output_low"]
    high = prediction["output_high"]
    expected = prediction["output_tokens"]

    fig = Figure(figsize=(7, 1.8))
    ax = fig.subplots()
    ax.hlines(0, low, high, linewidth=12, alpha=0.35, label="likely range")
    ax.plot(expected, 0, "o", markersize=11, label="prediction")
    ax.axvline(cutoff, color="red", linestyle="--")
    ax.text(
        cutoff - 5,
        0.4,
        "training answers were cut off near here",
        color="red",
        ha="right",
        fontsize=8,
    )
    ax.set_xlim(0, max(cutoff * 1.15, high * 1.1))
    ax.set_ylim(-0.7, 0.7)
    ax.set_yticks([])
    ax.set_xlabel("Answer length (tokens)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def comparison_table(rows, price_in=0.0, price_out=0.0):
    """Turn the prompt versions into a table for the app. Adds costs if prices are given."""
    table = pd.DataFrame(
        {
            "Version": [row["name"] for row in rows],
            "Prompt tokens": [row["prompt_tokens"] for row in rows],
            "Predicted answer": [row["output_tokens"] for row in rows],
            "Likely range": [f"{row['output_low']}-{row['output_high']}" for row in rows],
            "Total tokens": [row["total_tokens"] for row in rows],
            "Total vs original": [f"{row['total_change_pct']:+.0f}%" for row in rows],
            "Meaning match": [f"{row['similarity']:.2f}" for row in rows],
        }
    )
    if price_in > 0 or price_out > 0:
        costs = [estimate_cost(row, price_in, price_out)["cost"] for row in rows]
        table["Expected cost"] = [f"{cost:.5f}" for cost in costs]
    return table


def stat_card_html(label, value, sub="", accent=False):
    """HTML for one number card: a small label, a big value and an optional note."""
    css_class = "pf-card pf-accent" if accent else "pf-card"
    note = f'<div class="pf-sub">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="{css_class}">'
        f'<div class="pf-label">{html.escape(label)}</div>'
        f'<div class="pf-value">{html.escape(value)}</div>'
        f"{note}</div>"
    )