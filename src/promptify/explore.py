"""Look at the data: how long are prompts and responses?"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from promptify.config import FIGURES_DIR, PROCESSED_PAIRS_PATH, RANDOM_SEED

PERCENTILES = [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
MIN_ROWS_PER_MODEL = 200
MAX_POINTS_IN_SCATTER = 5_000


def baseline_mae(values):
    """Average error if we always guess the median.

    This is the score any real model has to beat.
    """
    return (values - values.median()).abs().mean()


def model_median_table(df, min_rows=MIN_ROWS_PER_MODEL):
    """Response length per chatbot model, for models with enough rows."""
    stats = df.groupby("model")["response_tokens"].agg(
        rows="count", median="median", mean="mean"
    )
    stats = stats[stats["rows"] >= min_rows]
    return stats.sort_values("median")


def print_summary(df):
    """Print the key numbers about prompt and response lengths."""
    columns = ["prompt_tokens", "response_tokens"]
    print("Token counts (with percentiles):")
    print(df[columns].describe(percentiles=PERCENTILES).round(1))
    print()

    median = df["response_tokens"].median()
    mae = baseline_mae(df["response_tokens"])
    print(
        f"Baseline: always guess the median ({median:.0f} tokens) "
        f"-> average error of {mae:.1f} tokens"
    )
    print()

    corr = df["prompt_tokens"].corr(df["response_tokens"], method="spearman")
    print(f"Rank correlation, prompt length vs response length: {corr:.2f}")
    print()

    print(f"Response length by model (models with at least {MIN_ROWS_PER_MODEL} rows):")
    print(model_median_table(df).round(1))


def save_figure(fig, name):
    """Save a figure into the reports/figures folder and return its path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_response_histogram(df):
    """Histogram of response lengths on a log scale."""
    values = df["response_tokens"]
    bins = np.logspace(0, np.log10(max(values.max(), 10)), 50)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=bins)
    ax.set_xscale("log")
    ax.axvline(values.median(), color="red", linestyle="--", label="median")
    ax.set_xlabel("Response length (tokens, log scale)")
    ax.set_ylabel("Number of responses")
    ax.set_title("How long are the responses?")
    ax.legend()
    return save_figure(fig, "response_length_histogram.png")


def plot_prompt_vs_response(df):
    """Scatter plot of prompt length against response length."""
    sample = df.sample(min(len(df), MAX_POINTS_IN_SCATTER), random_state=RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sample["prompt_tokens"], sample["response_tokens"], s=4, alpha=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Prompt length (tokens, log scale)")
    ax.set_ylabel("Response length (tokens, log scale)")
    ax.set_title("Do longer prompts get longer responses?")
    return save_figure(fig, "prompt_vs_response.png")


def plot_median_by_model(df):
    """Bar chart of the median response length for each chatbot model."""
    table = model_median_table(df)
    if table.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 0.4 * len(table) + 1.5))
    ax.barh(table.index, table["median"])
    ax.set_xlabel("Median response length (tokens)")
    ax.set_title("Different chatbots write different lengths")
    return save_figure(fig, "median_by_model.png")


def main():
    if not PROCESSED_PAIRS_PATH.exists():
        print(f"Cannot find {PROCESSED_PAIRS_PATH}. Run `python -m promptify.prepare` first.")
        return

    df = pd.read_csv(
        PROCESSED_PAIRS_PATH, usecols=["model", "prompt_tokens", "response_tokens"]
    )

    plt.switch_backend("Agg")  # draw straight to image files, no pop-up windows
    print_summary(df)

    paths = [
        plot_response_histogram(df),
        plot_prompt_vs_response(df),
        plot_median_by_model(df),
    ]
    print()
    print("Saved charts:")
    for path in paths:
        if path is not None:
            print(f"  {path}")


if __name__ == "__main__":
    main()