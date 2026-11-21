"""Final, honest evaluation of the models on the test set."""

import numpy as np
import pandas as pd

from promptify.config import (
    INTERVAL_COVERAGE,
    LIKELY_CUTOFF_TOKENS,
    PROCESSED_PAIRS_PATH,
)
from promptify.intervals import apply_interval, fit_interval, interval_coverage
from promptify.modeling import build_models, evaluate, make_inputs, predict_tokens
from promptify.train import TARGET, load_data

GLOBAL_BASELINE = "baseline: global median"
CHATBOT_BASELINE = "baseline: median per chatbot"
TOP_CHATBOTS = 5


def chatbot_median_predictions(train, other):
    """For each row of `other`, guess the median length of that chatbot in `train`.

    A chatbot never seen in `train` gets the overall median.
    """
    medians = train.groupby("model")[TARGET].median()
    overall_median = train[TARGET].median()
    return other["model"].map(medians).fillna(overall_median).to_numpy()


def hide_chatbot(inputs):
    """Return a copy of `inputs` where every row has the same chatbot name."""
    hidden = inputs.copy()
    hidden["model"] = "unknown"
    return hidden


def headline_table(y_true, predictions):
    """Score every set of predictions and compare each with both baselines."""
    rows = [{"model": name, **evaluate(y_true, pred)} for name, pred in predictions.items()]
    table = pd.DataFrame(rows)

    global_mae = table.loc[table["model"] == GLOBAL_BASELINE, "mae"].iloc[0]
    chatbot_mae = table.loc[table["model"] == CHATBOT_BASELINE, "mae"].iloc[0]
    table["vs_global_median_pct"] = (1 - table["mae"] / global_mae) * 100
    table["vs_chatbot_median_pct"] = (1 - table["mae"] / chatbot_mae) * 100
    return table


def per_chatbot_table(test, predicted, chatbot_baseline, low, high, top=TOP_CHATBOTS):
    """Compare the model with the per-chatbot baseline for the biggest chatbots."""
    frame = pd.DataFrame(
        {
            "model": test["model"].to_numpy(),
            "actual": test[TARGET].to_numpy(),
            "model_error": np.abs(test[TARGET].to_numpy() - predicted),
            "baseline_error": np.abs(test[TARGET].to_numpy() - chatbot_baseline),
            "inside_range": (test[TARGET].to_numpy() >= low) & (test[TARGET].to_numpy() <= high),
        }
    )
    biggest = frame["model"].value_counts().head(top).index
    table = (
        frame[frame["model"].isin(biggest)]
        .groupby("model")
        .agg(
            rows=("actual", "count"),
            chatbot_median_mae=("baseline_error", "mean"),
            model_mae=("model_error", "mean"),
            range_coverage=("inside_range", "mean"),
        )
    )
    table["better_pct"] = (1 - table["model_mae"] / table["chatbot_median_mae"]) * 100
    table["range_coverage"] = table["range_coverage"] * 100
    return table.sort_values("rows", ascending=False)


def length_bucket_table(actual, predicted):
    """Compare real and predicted lengths for short, medium and long answers."""
    frame = pd.DataFrame({"actual": np.asarray(actual), "predicted": np.asarray(predicted)})
    frame["real_length"] = pd.cut(
        frame["actual"],
        bins=[0, 100, 300, LIKELY_CUTOFF_TOKENS, np.inf],
        labels=["under 100", "100-299", f"300-{LIKELY_CUTOFF_TOKENS - 1}", f"{LIKELY_CUTOFF_TOKENS}+"],
        right=False,
    )
    return frame.groupby("real_length", observed=True).agg(
        rows=("actual", "count"),
        mean_actual=("actual", "mean"),
        mean_predicted=("predicted", "mean"),
    )


def main():
    if not PROCESSED_PAIRS_PATH.exists():
        print(f"Cannot find {PROCESSED_PAIRS_PATH}. Run `python -m promptify.prepare` first.")
        return

    df = load_data()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    x_train, y_train = make_inputs(train), train[TARGET]
    x_val, y_val = make_inputs(val), val[TARGET]
    x_test, y_test = make_inputs(test), test[TARGET]

    models = build_models()
    predictions = {
        GLOBAL_BASELINE: np.full(len(test), y_train.median()),
        CHATBOT_BASELINE: chatbot_median_predictions(train, test),
    }

    print("Training ridge with the chatbot name hidden...")
    no_chatbot = build_models()["ridge"].fit(hide_chatbot(x_train), y_train)
    predictions["ridge (chatbot name hidden)"] = predict_tokens(no_chatbot, hide_chatbot(x_test))

    for name in ("ridge", "xgboost"):
        print(f"Training {name}...")
        models[name].fit(x_train, y_train)
        predictions[name] = predict_tokens(models[name], x_test)

    print()
    print(f"TEST SET RESULTS ({len(test)} prompts the models have never seen)")
    print(headline_table(y_test, predictions).round(2).to_string(index=False))

    shifts = fit_interval(y_val, predict_tokens(models["ridge"], x_val), INTERVAL_COVERAGE)
    low, high = apply_interval(predictions["ridge"], shifts)
    coverage = interval_coverage(y_test, low, high)
    print()
    print(
        f"Prediction ranges: aimed to contain the real length {INTERVAL_COVERAGE:.0%} "
        f"of the time, actually did {coverage:.1%} on the test set."
    )

    print()
    print("Ridge vs the per-chatbot baseline, for the biggest chatbots:")
    chatbot_table = per_chatbot_table(
        test, predictions["ridge"], predictions[CHATBOT_BASELINE], low, high
    )
    print(chatbot_table.round(1).to_string())

    print()
    print("Ridge by real answer length (watch how the long answers are under-predicted):")
    print(length_bucket_table(y_test, predictions["ridge"]).round(1).to_string())

    print()
    print("How to read this:")
    print("- 'vs_chatbot_median_pct' is the fair score: the baseline already knows each chatbot's habits.")
    print("- 'ridge (chatbot name hidden)' shows what the prompt's words alone add.")
    print(f"- Answers in this data were mostly cut off near {LIKELY_CUTOFF_TOKENS} tokens, so long answers look shorter than they really are.")


if __name__ == "__main__":
    main()