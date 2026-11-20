"""Token counting helpers."""

from functools import lru_cache

import tiktoken

from promptify.config import DEFAULT_CONTEXT_WINDOW, DEFAULT_ENCODING


@lru_cache(maxsize=None)
def _get_encoding(encoding_name: str):
    """Load a tokenizer once and reuse it (loading is slow)."""
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING) -> int:
    """Return how many tokens `text` uses."""
    encoding = _get_encoding(encoding_name)
    # disallowed_special=() lets text containing strings like "<|endoftext|>"
    # be counted instead of raising an error.
    return len(encoding.encode(text, disallowed_special=()))


def context_usage_percent(
    total_tokens: int, context_window: int = DEFAULT_CONTEXT_WINDOW
) -> float:
    """Share of the model's context window used, as a percentage."""
    return total_tokens / context_window * 100


if __name__ == "__main__":
    sample = "Explain database normalization in simple words."
    n = count_tokens(sample)
    print(f"Text: {sample!r}")
    print(f"Tokens: {n}")
    print(f"Context used: {context_usage_percent(n):.4f}%")