"""Split the data into train, validation and test sets."""

import numpy as np

from promptify.config import RANDOM_SEED

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15  # whatever is left over (15%) becomes the test set


def add_split_column(df, seed=RANDOM_SEED):
    """Return a copy of `df` with a `split` column: "train", "val" or "test".

    The same seed always gives the same split, so every later step sees
    exactly the same train and test rows.
    """
    n_rows = len(df)
    n_train = int(n_rows * TRAIN_FRACTION)
    n_val = int(n_rows * VAL_FRACTION)

    rng = np.random.default_rng(seed)
    shuffled_positions = rng.permutation(n_rows)

    labels = np.full(n_rows, "test", dtype=object)
    labels[shuffled_positions[:n_train]] = "train"
    labels[shuffled_positions[n_train : n_train + n_val]] = "val"

    result = df.copy()
    result["split"] = labels
    return result