"""Download chat data from Hugging Face and turn it into (prompt, response) pairs."""

import argparse

import pandas as pd

from promptify.config import (
    DATASET_LANGUAGE,
    DATASET_NAME,
    DEFAULT_NUM_ROWS,
    RANDOM_SEED,
    RAW_DIR,
    RAW_PAIRS_PATH,
)


def extract_first_exchange(conversation):
    """Return (prompt, response) for the first user/assistant exchange.

    Returns None if the conversation does not start with a user message
    followed by an assistant message, or if either text is empty.
    """
    if not conversation or len(conversation) < 2:
        return None

    first, second = conversation[0], conversation[1]
    if first.get("role") != "user" or second.get("role") != "assistant":
        return None

    prompt = (first.get("content") or "").strip()
    response = (second.get("content") or "").strip()
    if not prompt or not response:
        return None

    return prompt, response


def build_pairs(rows, max_rows, language=DATASET_LANGUAGE):
    """Filter dataset rows and return a DataFrame of prompt/response pairs.

    Keeps only rows in the chosen language that were not redacted, and drops
    repeated prompts so the same prompt cannot end up in both train and test.
    Stops as soon as `max_rows` pairs have been collected.
    """
    records = []
    seen_prompts = set()

    for row in rows:
        if row["language"] != language or row["redacted"]:
            continue

        pair = extract_first_exchange(row["conversation"])
        if pair is None:
            continue

        prompt, response = pair
        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)

        records.append(
            {
                "conversation_id": row["conversation_id"],
                "model": row["model"],
                "prompt": prompt,
                "response": response,
            }
        )
        if len(records) >= max_rows:
            break

    return pd.DataFrame(records)


def download_pairs(max_rows=DEFAULT_NUM_ROWS):
    """Stream the dataset from Hugging Face, build pairs and save them as a CSV."""
    # Imported here so that the rest of this file (and its tests) work even
    # when the `datasets` library is not needed.
    from datasets import load_dataset

    # streaming=True reads the data piece by piece instead of downloading
    # the whole dataset first.
    stream = load_dataset(DATASET_NAME, split="train", streaming=True)
    stream = stream.shuffle(seed=RANDOM_SEED, buffer_size=10_000)

    df = build_pairs(stream, max_rows)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PAIRS_PATH, index=False)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Download LMSYS-Chat-1M and save prompt/response pairs."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_NUM_ROWS,
        help="How many prompt/response pairs to collect.",
    )
    args = parser.parse_args()

    print(f"Collecting {args.rows} pairs from {DATASET_NAME} (this can take a few minutes)...")
    df = download_pairs(args.rows)

    if df.empty:
        print("No pairs were collected. Check your Hugging Face login and dataset access.")
        return

    print(f"Saved {len(df)} pairs to {RAW_PAIRS_PATH}")
    print()
    print(df.head())
    print()
    print("Pairs per model (top 5):")
    print(df["model"].value_counts().head())


if __name__ == "__main__":
    main()