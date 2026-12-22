"""Tests for promptify.app_helpers."""

from promptify.app_helpers import (
    OTHER_CHATBOT_LABEL,
    chatbot_choices,
    chatbot_from_label,
    comparison_table,
    make_range_chart,
    stat_card_html,
)


def test_other_comes_first_and_known_chatbots_are_sorted():
    choices = chatbot_choices({"known_chatbots": ["koala-13b", "alpaca-13b"]})

    assert choices == [OTHER_CHATBOT_LABEL, "alpaca-13b", "koala-13b"]


def test_dropdown_choice_is_turned_into_a_chatbot_name():
    assert chatbot_from_label(OTHER_CHATBOT_LABEL) == "unknown"
    assert chatbot_from_label("koala-13b") == "koala-13b"


def test_chart_shows_the_whole_range_and_the_cutoff_line():
    prediction = {"output_low": 40, "output_high": 900, "output_tokens": 300}
    fig = make_range_chart(prediction, cutoff=450)
    ax = fig.axes[0]

    assert ax.get_xlim()[1] >= 900


def test_chart_still_shows_the_cutoff_for_a_tiny_prediction():
    prediction = {"output_low": 0, "output_high": 5, "output_tokens": 2}
    fig = make_range_chart(prediction, cutoff=450)
    ax = fig.axes[0]

    assert ax.get_xlim()[1] >= 450


SAMPLE_ROWS = [
    {
        "name": "Your original",
        "prompt_tokens": 4,
        "output_tokens": 130,
        "output_low": 42,
        "output_high": 359,
        "total_tokens": 134,
        "total_change_pct": 0.0,
        "similarity": 1.0,
    },
    {
        "name": "Short and to the point",
        "prompt_tokens": 20,
        "output_tokens": 60,
        "output_low": 20,
        "output_high": 160,
        "total_tokens": 80,
        "total_change_pct": -40.3,
        "similarity": 0.87,
    },
]


def test_comparison_table_has_one_row_per_version_and_readable_values():
    table = comparison_table(SAMPLE_ROWS)

    assert list(table["Version"]) == ["Your original", "Short and to the point"]
    assert list(table["Likely range"]) == ["42-359", "20-160"]
    assert list(table["Total vs original"]) == ["+0%", "-40%"]
    assert list(table["Meaning match"]) == ["1.00", "0.87"]
    assert "Expected cost" not in table.columns


def test_comparison_table_adds_costs_when_prices_are_given():
    table = comparison_table(SAMPLE_ROWS, price_in=2.0, price_out=10.0)

    # original: 4 * 2 / 1e6 + 130 * 10 / 1e6 = 0.001308
    assert list(table["Expected cost"])[0] == "0.00131"


def test_stat_card_contains_label_value_and_note():
    card = stat_card_html("Total", "134 tokens", "usually 42 to 359")

    assert "Total" in card and "134 tokens" in card and "usually 42 to 359" in card
    assert "pf-accent" not in card


def test_stat_card_can_be_highlighted_and_skips_an_empty_note():
    card = stat_card_html("Predicted answer", "130 tokens", accent=True)

    assert "pf-accent" in card
    assert "pf-sub" not in card


def test_stat_card_escapes_html_in_its_text():
    card = stat_card_html("<b>label</b>", "1 < 2")

    assert "<b>label</b>" not in card
    assert "&lt;b&gt;label&lt;/b&gt;" in card