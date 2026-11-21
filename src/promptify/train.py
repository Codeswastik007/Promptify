"""Train the models and compare them on the validation set."""

import time

import pandas as pd

from promptify.config import MODEL_COMPARISON_PATH, PROCESSED_PAIRS_PATH, REPORTS_DIR
from promptify.modeling import (
    BASELINE_NAME,
    build_models,
    evaluate,
    make_inputs,
    predict_tokens,
)
from promptify.split import add_split_column

TARGET = "response_tokens"


def load_data():
    """Load the processed pairs and label each row train, val or test."""
    df = pd.read_csv(
        PROCESSED_PAIRS_PATH,
        usecols=["prompt", "model", "prompt_tokens", TARGET],
        keep_default_na=False,
    )
    return add_split_column(df)


def compare_models(df):
    """Train every model on the training rows and score it on the validation rows."""
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    x_train, y_train = make_inputs(train), train[TARGET]
    x_val, y_val = make_inputs(val), val[TARGET]

    results = []
    for name, model in build_models().items():
        print(f"Training {name}...")
        start = time.perf_counter()
        model.fit(x_train, y_train)
        seconds = time.perf_counter() - start

        scores = evaluate(y_val, predict_tokens(model, x_val))
        results.append({"model": name, "train_seconds": seconds, **scores})

    table = pd.DataFrame(results)
    baseline_mae = table.loc[table["model"] == BASELINE_NAME, "mae"].iloc[0]
    table["better_than_baseline_pct"] = (1 - table["mae"] / baseline_mae) * 100
    return table


def main():
    if not PROCESSED_PAIRS_PATH.exists():
        print(f"Cannot find {PROCESSED_PAIRS_PATH}. Run `python -m promptify.prepare` first.")
        return

    df = load_data()
    print("Rows per split:")
    print(df["split"].value_counts().to_string())
    print()

    table = compare_models(df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(MODEL_COMPARISON_PATH, index=False)

    print()
    print("Scores on the validation set (lower mae is better):")
    print(table.round(2).to_string(index=False))
    print()
    print(f"Saved to {MODEL_COMPARISON_PATH}")


if __name__ == "__main__":
    main()