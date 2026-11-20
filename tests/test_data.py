"""Tests for promptify.data. They use fake rows, so no internet is needed."""

from promptify.data import build_pairs, extract_first_exchange


def make_row(prompt, response, conv_id="1", language="English", redacted=False):
    """Build a fake dataset row shaped like a real LMSYS-Chat-1M row."""
    return {
        "conversation_id": conv_id,
        "model": "vicuna-13b",
        "language": language,
        "redacted": redacted,
        "conversation": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
    }


def test_extract_first_exchange_returns_cleaned_prompt_and_response():
    conversation = [
        {"role": "user", "content": "  Hi  "},
        {"role": "assistant", "content": " Hello "},
    ]
    assert extract_first_exchange(conversation) == ("Hi", "Hello")


def test_extract_first_exchange_rejects_bad_conversations():
    user = {"role": "user", "content": "Hi"}
    assistant = {"role": "assistant", "content": "Hello"}
    empty_user = {"role": "user", "content": "   "}

    assert extract_first_exchange([]) is None
    assert extract_first_exchange([user]) is None
    assert extract_first_exchange([assistant, user]) is None
    assert extract_first_exchange([empty_user, assistant]) is None


def test_build_pairs_filters_language_redacted_and_duplicates():
    rows = [
        make_row("A", "a", conv_id="1"),
        make_row("A", "a again", conv_id="2"),  # same prompt: dropped
        make_row("B", "b", conv_id="3", language="French"),  # wrong language
        make_row("C", "c", conv_id="4", redacted=True),  # redacted
        make_row("D", "d", conv_id="5"),
    ]
    df = build_pairs(rows, max_rows=10)
    assert list(df["prompt"]) == ["A", "D"]


def test_build_pairs_stops_at_max_rows():
    rows = [make_row(f"prompt {i}", "reply", conv_id=str(i)) for i in range(10)]
    assert len(build_pairs(rows, max_rows=3)) == 3