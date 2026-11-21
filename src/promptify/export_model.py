"""Train the final model, calibrate its prediction ranges, and save it to disk."""

import argparse
from datetime import date

import joblib

from promptify.config import (
    INTERVAL_COVERAGE,
    LIKELY_CUTOFF_TOKENS,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_PAIRS_PATH,
)
from promptify.intervals import fit_interval
from promptify.modeling import build_models, make_inputs, predict_tokens
from promptify.train import TARGET, load_data


def export_model(model_name="ridge"):
    """Train on the training rows, calibrate on the validation rows, and save."""
    df = load_data()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    model = build_models()[model_name]
    model.fit(make_inputs(train), train[TARGET])

    val_predictions = predict_tokens(model, make_inputs(val))
    shifts = fit_interval(val[TARGET], val_predictions, INTERVAL_COVERAGE)

    artifact = {
        "model": model,
        "model_name": model_name,
        "interval_shifts": shifts,
        "interval_coverage": INTERVAL_COVERAGE,
        "known_chatbots": sorted(train["model"].unique()),
        "likely_cutoff_tokens": LIKELY_CUTOFF_TOKENS,
        "trained_on_rows": len(train),
        "created": date.today().isoformat(),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    return artifact


def main():
    parser = argparse.ArgumentParser(description="Train and save the final model.")
    parser.add_argument(
        "--model",
        choices=["ridge", "xgboost"],
        default="ridge",
        help="Which model to save (default: ridge).",
    )
    args = parser.parse_args()

    if not PROCESSED_PAIRS_PATH.exists():
        print(f"Cannot find {PROCESSED_PAIRS_PATH}. Run `python -m promptify.prepare` first.")
        return

    print(f"Training {args.model} and saving it...")
    artifact = export_model(args.model)

    size_kb = MODEL_PATH.stat().st_size / 1024
    low_shift, high_shift = artifact["interval_shifts"]
    print(f"Saved to {MODEL_PATH} ({size_kb:.0f} KB)")
    print(f"Chatbots the model knows: {len(artifact['known_chatbots'])}")
    print(f"Range shifts on the log scale: {low_shift:.2f} to {high_shift:.2f}")


if __name__ == "__main__":
    main()