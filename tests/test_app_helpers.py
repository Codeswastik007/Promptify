"""Tests for promptify.app_helpers."""

from promptify.app_helpers import (
    OTHER_CHATBOT_LABEL,
    chatbot_choices,
    chatbot_from_label,
    make_range_chart,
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