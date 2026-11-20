"""Turn a prompt's text into numbers a model can learn from."""

import re

import pandas as pd

from promptify.config import PROCESSED_PAIRS_PATH

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

QUESTION_WORDS = {
    "what", "why", "how", "who", "when", "where", "which",
    "can", "could", "is", "are", "do", "does", "did", "will", "would", "should",
}

# Each pattern looks for a group of words that hints at the kind of answer wanted.
# A prompt that matches gets a 1 for that feature, otherwise a 0.
KEYWORD_PATTERNS = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in {
        "kw_write": r"\b(write|compose|draft|generate|create)\b",
        "kw_long_form": r"\b(story|stories|essay|article|blog|poem|song|letter|email|report)\b",
        "kw_explain": r"\b(explain|describe|why|how does|how do|what is|what are|tell me about|difference between|compare)\b",
        "kw_list": r"\b(lists?|steps?|ideas?|examples?|ways|tips?|outline|bullets?)\b",
        "kw_summarize": r"\b(summari[sz]e|summary|tl;?dr|paraphrase|rewrite|rephrase|shorten)\b",
        "kw_translate": r"\b(translate|translation)\b",
        "kw_code": r"\b(code|coding|python|javascript|typescript|java|sql|function|script|program|regex|html|css|bug|api|algorithm)\b",
        "kw_math": r"\b(calculate|solve|equation|compute|probability|derivative|integral|math)\b",
        "kw_short_cue": r"\b(briefly|brief|short|concise|succinct|one word|one sentence|single sentence|yes or no|true or false|quickly|in a few words|just the answer|only the answer)\b",
        "kw_long_cue": r"\b(detailed|in detail|in depth|in-depth|comprehensive|thorough|step by step|step-by-step|elaborate|lengthy|extensive|long)\b",
        "kw_roleplay": r"\b(you are|act as|pretend|imagine|role-?play)\b",
    }.items()
}

GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|hola|yo|sup|good morning|good evening|good afternoon)\b",
    re.IGNORECASE,
)

# Finds requests like "500 words", "3 bullet points" or "five examples".
COUNT_PATTERN = re.compile(
    r"\b(\d{1,4}|one|two|three|four|five|six|seven|eight|nine|ten)[\s-]+"
    r"(words?|sentences?|paragraphs?|lines?|bullet points?|bullets?|points?"
    r"|items?|examples?|ideas?|ways?|tips?|steps?)\b",
    re.IGNORECASE,
)


def requested_count(prompt):
    """Return (words_requested, items_requested) found in the prompt, or (0, 0)."""
    match = COUNT_PATTERN.search(prompt)
    if match is None:
        return 0, 0

    amount = match.group(1).lower()
    unit = match.group(2).lower()
    number = int(amount) if amount.isdigit() else NUMBER_WORDS[amount]

    if unit.startswith("word"):
        return number, 0
    return 0, number


def extract_features(prompt):
    """Return a dictionary of numeric features for one prompt."""
    words = prompt.split()

    features = {
        "n_chars": len(prompt),
        "n_words": len(words),
        "n_lines": prompt.count("\n") + 1,
        "n_question_marks": prompt.count("?"),
        "has_code_block": int("```" in prompt),
        "is_greeting": int(bool(GREETING_PATTERN.match(prompt.strip())) and len(words) <= 4),
        "starts_with_question_word": int(
            bool(words) and words[0].lower().strip("?,.!:;") in QUESTION_WORDS
        ),
    }

    for name, pattern in KEYWORD_PATTERNS.items():
        features[name] = int(bool(pattern.search(prompt)))

    features["req_words"], features["req_items"] = requested_count(prompt)
    return features


FEATURE_NAMES = list(extract_features("").keys())


def build_features(df):
    """Return a table with one row of features for each prompt in `df`."""
    rows = [extract_features(prompt) for prompt in df["prompt"]]
    return pd.DataFrame(rows, index=df.index, columns=FEATURE_NAMES)


def feature_report(df):
    """For each feature: how often it fires, and how it relates to response length."""
    features = build_features(df)
    report = pd.DataFrame(
        {
            "share_nonzero": (features != 0).mean(),
            "spearman_vs_response": features.corrwith(
                df["response_tokens"], method="spearman"
            ),
        }
    )
    order = report["spearman_vs_response"].abs().sort_values(ascending=False).index
    return report.loc[order]


def main():
    if not PROCESSED_PAIRS_PATH.exists():
        print(f"Cannot find {PROCESSED_PAIRS_PATH}. Run `python -m promptify.prepare` first.")
        return

    df = pd.read_csv(
        PROCESSED_PAIRS_PATH,
        usecols=["prompt", "response_tokens"],
        keep_default_na=False,
    )

    print(f"Computing {len(FEATURE_NAMES)} features for {len(df)} prompts...")
    print()
    print("Features, strongest link to response length first:")
    print(feature_report(df).round(3))


if __name__ == "__main__":
    main()