"""Tests for promptify.improve. The local model is faked, so nothing needs to be running."""

from helpers import fake_counter, make_tiny_artifact

from promptify.improve import (
    STYLES,
    clean_rewrite,
    compare_versions,
    make_candidates,
    wrap_prompt,
)

ARTIFACT = make_tiny_artifact()


def test_clean_rewrite_removes_quotes_labels_tags_and_fences():
    assert clean_rewrite('"Explain gravity."') == "Explain gravity."
    assert clean_rewrite("\u201cExplain gravity.\u201d") == "Explain gravity."
    assert clean_rewrite("Rewritten prompt: Explain gravity.") == "Explain gravity."
    assert clean_rewrite("Improved Prompt:\nExplain gravity.") == "Explain gravity."
    assert clean_rewrite("<prompt>Explain gravity.</prompt>") == "Explain gravity."
    assert clean_rewrite("```\nExplain gravity.\n```") == "Explain gravity."
    assert clean_rewrite("   Explain gravity.   ") == "Explain gravity."


def test_clean_rewrite_keeps_normal_text_unchanged():
    text = "Explain gravity in two sentences, for a beginner."
    assert clean_rewrite(text) == text


def test_wrap_prompt_puts_the_prompt_between_tags():
    wrapped = wrap_prompt("rotation of earth")

    assert "<prompt>\nrotation of earth\n</prompt>" in wrapped


def test_make_candidates_asks_once_per_style_and_uses_the_instructions():
    calls = []

    def fake_generate(prompt, **options):
        calls.append((prompt, options))
        return {"text": f"Rewrite number {len(calls)}"}

    candidates = make_candidates("rotation of earth", model="some-model", generate_fn=fake_generate)

    assert [c["name"] for c in candidates] == [name for name, _ in STYLES]
    assert len(calls) == len(STYLES)
    assert "<prompt>" in calls[0][0]
    assert calls[0][1]["system"] == STYLES[0][1]
    assert calls[0][1]["model"] == "some-model"


def test_make_candidates_skips_empty_and_repeated_rewrites():
    replies = iter([{"text": "   "}, {"text": "ROTATION OF EARTH"}])

    candidates = make_candidates("rotation of earth", generate_fn=lambda *args, **kwargs: next(replies))

    assert candidates == []


def fake_embed(texts):
    """Original and first rewrite point the same way; the second rewrite points elsewhere."""
    vectors = {0: [1.0, 0.0], 1: [0.95, 0.05], 2: [0.0, 1.0]}
    return [vectors[i] for i in range(len(texts))]


def test_compare_versions_predicts_every_version_and_flags_a_changed_meaning():
    candidates = [
        {"name": "Short", "prompt": "write a long story"},
        {"name": "Odd", "prompt": "what is two plus two"},
    ]
    rows = compare_versions(
        "write an essay about the sea",
        candidates,
        "bot-a",
        ARTIFACT,
        embed_fn=fake_embed,
        count_fn=fake_counter,
    )

    assert [row["name"] for row in rows] == ["Your original", "Short", "Odd"]
    assert rows[0]["similarity"] > 0.999
    assert rows[0]["total_change_pct"] == 0
    assert rows[1]["meaning_may_have_changed"] is False
    assert rows[2]["meaning_may_have_changed"] is True
    assert rows[2]["output_tokens"] < rows[0]["output_tokens"]  # a quick question gets a shorter answer
    assert rows[2]["total_change_pct"] < 0


def test_compare_versions_works_with_no_candidates():
    rows = compare_versions(
        "write an essay about the sea",
        [],
        "bot-a",
        ARTIFACT,
        embed_fn=lambda texts: [[1.0, 0.0]] * len(texts),
        count_fn=fake_counter,
    )

    assert len(rows) == 1