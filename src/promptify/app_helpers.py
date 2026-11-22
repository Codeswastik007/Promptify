"""Small helpers for the web app. They do not use Streamlit, so they can be tested."""

from matplotlib.figure import Figure

from promptify.predict import UNKNOWN_CHATBOT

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