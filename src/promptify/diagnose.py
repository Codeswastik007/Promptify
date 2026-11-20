"""Check whether response lengths look cut off at a maximum length."""

import pandas as pd

from promptify.config import PROCESSED_PAIRS_PATH

BIN_WIDTH = 50
MAX_BIN = 800
TOP_MODELS = 2


def length_bin_counts(values, bin_width=BIN_WIDTH, max_value=MAX_BIN):
    """Count how many values fall in each length range.

    Ranges are `bin_width` tokens wide. Everything from `max_value` upward
    goes into one last range.
    """
    starts = list(range(0, max_value, bin_width))
    edges = starts + [max_value, float("inf")]
    labels = [f"{start}-{start + bin_width - 1}" for start in starts] + [f"{max_value}+"]
    ranges = pd.cut(values, bins=edges, labels=labels, right=False)
    return ranges.value_counts(sort=False)


def print_length_bins(title, values):
    """Print a simple text bar chart of response lengths."""
    counts = length_bin_counts(values)
    shares = counts / counts.sum()

    print(title)
    for label, count in counts.items():
        bar = "#" * round(shares[label] * 200)
        print(f"  {label:>9} {count:6d} {bar}")
    print()


def main():
    if not PROCESSED_PAIRS_PATH.exists():
        print(f"Cannot find {PROCESSED_PAIRS_PATH}. Run `python -m promptify.prepare` first.")
        return

    df = pd.read_csv(PROCESSED_PAIRS_PATH, usecols=["model", "response_tokens"])

    print_length_bins("All models", df["response_tokens"])
    for model in df["model"].value_counts().head(TOP_MODELS).index:
        print_length_bins(model, df.loc[df["model"] == model, "response_tokens"])

    print("How to read this: natural lengths fade out smoothly.")
    print("A long plateau followed by a sudden drop suggests answers were cut off.")


if __name__ == "__main__":
    main()