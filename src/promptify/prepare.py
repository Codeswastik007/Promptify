"""Count the tokens in every prompt and response, and save the result."""

import pandas as pd

from promptify.config import PROCESSED_DIR, PROCESSED_PAIRS_PATH, RAW_PAIRS_PATH
from promptify.tokens import count_tokens


def add_token_counts(df, count_fn=count_tokens):
    """Return a copy of `df` with `prompt_tokens` and `response_tokens` columns.

    `count_fn` is the function used to count tokens. It defaults to our real
    tokenizer; tests pass in a simpler one so they run without internet.
    """
    result = df.copy()
    result["prompt_tokens"] = result["prompt"].map(count_fn)
    result["response_tokens"] = result["response"].map(count_fn)
    return result


def prepare_dataset():
    """Read the raw pairs, count tokens, and save the processed file."""
    # keep_default_na=False: otherwise pandas would turn a prompt that is
    # literally "None" or "NA" into a missing value.
    raw = pd.read_csv(RAW_PAIRS_PATH, keep_default_na=False)
    df = add_token_counts(raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PAIRS_PATH, index=False)
    return df


def main():
    if not RAW_PAIRS_PATH.exists():
        print(f"Cannot find {RAW_PAIRS_PATH}. Run `python -m promptify.data` first.")
        return

    print("Counting tokens (can take up to a minute)...")
    df = prepare_dataset()

    print(f"Saved {len(df)} rows to {PROCESSED_PAIRS_PATH}")
    print()
    print(df[["prompt_tokens", "response_tokens"]].describe().round(1))


if __name__ == "__main__":
    main()