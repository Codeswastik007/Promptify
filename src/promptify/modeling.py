"""Build the inputs and the models that predict response length."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from promptify.config import RANDOM_SEED
from promptify.features import FEATURE_NAMES, build_features

BASELINE_NAME = "baseline (median)"
NUMBER_COLUMNS = ["prompt_tokens"] + FEATURE_NAMES
TFIDF_MAX_FEATURES = 5_000


def make_inputs(df):
    """Return the table of inputs the models expect.

    `df` needs the columns `prompt`, `model` and `prompt_tokens`.
    """
    features = build_features(df)
    base = df[["prompt", "model", "prompt_tokens"]]
    return pd.concat([base, features], axis=1)


def build_preprocessor(scale_numbers):
    """Turn the input table into numbers: words, chatbot name, and our features."""
    if scale_numbers:
        # Linear models work better when big counts are squashed (log) and
        # every column has a similar size (scaler). Tree models don't need this.
        numbers = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
    else:
        numbers = "passthrough"

    return ColumnTransformer(
        [
            (
                "words",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5,
                    max_features=TFIDF_MAX_FEATURES,
                    sublinear_tf=True,
                ),
                "prompt",
            ),
            ("chatbot", OneHotEncoder(handle_unknown="ignore"), ["model"]),
            ("numbers", numbers, NUMBER_COLUMNS),
        ]
    )


def log_target(regressor):
    """Wrap a model so it learns on log(1 + tokens) and answers in tokens."""
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1
    )


def build_models():
    """Return the models to compare, simplest first."""
    ridge = Pipeline(
        [
            ("prep", build_preprocessor(scale_numbers=True)),
            ("model", Ridge(alpha=3.0)),
        ]
    )
    xgboost = Pipeline(
        [
            ("prep", build_preprocessor(scale_numbers=False)),
            (
                "model",
                XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    return {
        BASELINE_NAME: DummyRegressor(strategy="median"),
        "ridge": log_target(ridge),
        "xgboost": log_target(xgboost),
    }


def predict_tokens(model, inputs):
    """Predict response tokens. A length can never be negative, so clip at 0."""
    return np.clip(model.predict(inputs), 0, None)


def evaluate(y_true, y_pred):
    """Return the scores that compare predictions with the real lengths."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = np.abs(y_true - y_pred)

    if np.ptp(y_pred) == 0:
        # A model that always guesses the same number has no ranking to measure.
        spearman = float("nan")
    else:
        spearman = pd.Series(y_pred).corr(pd.Series(y_true), method="spearman")

    return {
        "mae": errors.mean(),
        "median_abs_error": float(np.median(errors)),
        "spearman": spearman,
    }