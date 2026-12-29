"""The Promptify web app: predict an answer's length, and improve a rough prompt."""

import streamlit as st

from promptify.app_helpers import (
    chatbot_choices,
    chatbot_from_label,
    comparison_table,
    stat_card_html,
)
from promptify.config import DEFAULT_CONTEXT_WINDOW, DEFAULT_LLM_MODEL
from promptify.improve import improve_prompt
from promptify.llm import OllamaError
from promptify.predict import estimate_cost, load_artifact, predict_output
from promptify.tokens import context_usage_percent

# Warm paper, dark ink, one terracotta accent. The main colours are set in
# .streamlit/config.toml; this adds the finer details.
STYLES = """
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 980px;
    padding-top: 2.2rem;
}
[data-testid="stDeployButton"], footer { display: none; }

.pf-title, .pf-value { font-family: Georgia, "Times New Roman", serif; }
.pf-title {
    font-size: 2.8rem; font-weight: 700; line-height: 1.05;
    margin: 0; color: #26231E;
}
.pf-tagline { color: #6B6459; font-size: 1.05rem; margin: 0.35rem 0 1rem 0; }
.pf-rule { border: 0; border-top: 2px solid #26231E; margin: 0 0 1.6rem 0; }

.pf-card {
    background: #FFFDF8; border: 1px solid #DDD3C0; border-radius: 8px;
    padding: 0.9rem 1.1rem; margin-bottom: 0.9rem;
}
.pf-accent { border-left: 5px solid #B5482F; }
.pf-label {
    font-size: 0.72rem; letter-spacing: 0.09em; text-transform: uppercase;
    color: #6B6459; margin-bottom: 0.25rem;
}
.pf-value { font-size: 2rem; line-height: 1.1; color: #26231E; }
.pf-sub { font-size: 0.85rem; color: #6B6459; margin-top: 0.3rem; }

button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 600; }
"""

RELIABILITY_NOTES = """
**How well does it work?**
- On 3,000 prompts it had never seen, its average error was about 79 tokens.
  Guessing each chatbot's typical answer length gave about 117.
- The ranges contained the real length about 81% of the time, but they are wide,
  because answer length is genuinely hard to predict.

**What to keep in mind**
- It learned from conversations with older chatbots (such as Vicuna, Koala and Claude 1).
  For newer models, treat the numbers as rough guides.
- Answers in the training data were mostly cut off near 450 tokens,
  so long answers are predicted too short.
- Tokens are counted with OpenAI's tokenizer. Other providers count slightly differently.
- When comparing prompt versions, differences smaller than the likely ranges are not meaningful.
"""


def show_cards(cards):
    """Show a row of number cards. Each card is (label, value, note, highlighted)."""
    for column, (label, value, note, accent) in zip(st.columns(len(cards)), cards):
        column.markdown(stat_card_html(label, value, note, accent), unsafe_allow_html=True)


def show_prediction(prediction, context_window, price_in, price_out):
    """Show the numbers, the cost and any warnings for one prediction."""
    range_note = (
        f"usually {prediction['output_low']:,} to {prediction['output_high']:,} "
        f"({prediction['range_coverage']:.0%} of the time)"
    )
    show_cards(
        [
            ("Your prompt", f"{prediction['prompt_tokens']:,} tokens", "", False),
            ("Predicted answer", f"{prediction['output_tokens']:,} tokens", range_note, True),
            ("Total", f"{prediction['total_tokens']:,} tokens", "", False),
        ]
    )

    percent = context_usage_percent(prediction["total_tokens"], context_window)
    st.markdown(
        f'<p class="pf-sub">That uses about <b>{percent:.2f}%</b> of a '
        f"{context_window:,}-token context window.</p>",
        unsafe_allow_html=True,
    )

    if price_in > 0 or price_out > 0:
        cost = estimate_cost(prediction, price_in, price_out)
        show_cards(
            [
                ("Cost, low end", f"{cost['cost_low']:.5f}", "", False),
                ("Cost, expected", f"{cost['cost']:.5f}", "", True),
                ("Cost, high end", f"{cost['cost_high']:.5f}", "", False),
            ]
        )

    if not prediction["chatbot_known"]:
        st.info(
            "No specific chatbot was chosen (or it is not in the training data), "
            "so this is a guess for an average chatbot."
        )
    if prediction["high_end_near_cutoff"]:
        st.warning(
            "The top of the range reaches the length where the training answers "
            "were cut off, so the real answer could be longer."
        )


def predict_tab(artifact, chatbot_label, context_window, price_in, price_out):
    """The tab where you type a prompt and see the predicted answer length."""
    prompt = st.text_area(
        "Your prompt",
        height=200,
        placeholder="Type or paste the prompt you plan to send...",
        key="predict_prompt",
    )

    if st.button("Predict", type="primary"):
        try:
            st.session_state["prediction"] = predict_output(
                prompt, chatbot_from_label(chatbot_label), artifact=artifact
            )
        except ValueError as error:
            st.session_state.pop("prediction", None)
            st.warning(str(error))

    prediction = st.session_state.get("prediction")
    if prediction is not None:
        show_prediction(prediction, context_window, price_in, price_out)


def show_improvement(rows, price_in, price_out):
    """Show the table that compares the prompt versions, then each version's text."""
    st.dataframe(comparison_table(rows, price_in, price_out), hide_index=True)
    st.caption(
        "Meaning match: 1.00 means identical meaning. Use the copy button in the "
        "top-right corner of a prompt to take it with you."
    )

    for row in rows:
        st.markdown(f"**{row['name']}**")
        st.code(row["prompt"], language=None)
        if row["meaning_may_have_changed"]:
            st.warning(
                f"The meaning may have changed (match {row['similarity']:.2f}). "
                "Read this version carefully before using it."
            )


def improve_tab(artifact, chatbot_label, price_in, price_out):
    """The tab where a rough prompt is rewritten and the versions are compared."""
    st.write(
        f"Paste a rough prompt. The local model ({DEFAULT_LLM_MODEL}) rewrites it, "
        "and Promptify predicts what each version will cost."
    )
    rough_prompt = st.text_area(
        "Your rough prompt",
        height=150,
        placeholder="For example: rotation of earth",
        key="improve_prompt",
    )

    if st.button("Improve my prompt", type="primary"):
        try:
            with st.spinner("Asking the local model. This can take a minute or two on a slow computer..."):
                rows = improve_prompt(
                    rough_prompt, chatbot_from_label(chatbot_label), artifact=artifact
                )
            st.session_state["improvement"] = rows
        except (OllamaError, ValueError) as error:
            st.session_state.pop("improvement", None)
            st.error(str(error))

    rows = st.session_state.get("improvement")
    if rows:
        if len(rows) == 1:
            st.info("The model did not produce a usable rewrite this time. Try again.")
        show_improvement(rows, price_in, price_out)


def main():
    st.set_page_config(page_title="Promptify")
    st.markdown(f"<style>{STYLES}</style>", unsafe_allow_html=True)
    st.markdown(
        '<h1 class="pf-title">Promptify</h1>'
        '<p class="pf-tagline">Predict how long an LLM\'s answer will be, '
        "and improve your prompt before you send it.</p>"
        '<hr class="pf-rule">',
        unsafe_allow_html=True,
    )

    try:
        artifact = load_artifact()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    with st.sidebar:
        st.header("Settings")
        chatbot_label = st.selectbox(
            "Which chatbot will answer?",
            chatbot_choices(artifact),
            help="Pick 'Other / not listed' for any chatbot that is not in the list.",
        )
        context_window = st.number_input(
            "Context window (tokens)",
            min_value=1_000,
            value=DEFAULT_CONTEXT_WINDOW,
            step=1_000,
        )
        st.subheader("Prices (optional)")
        price_in = st.number_input("Input price per million tokens", min_value=0.0, value=0.0, step=0.5)
        price_out = st.number_input("Output price per million tokens", min_value=0.0, value=0.0, step=0.5)
        st.caption("Copy the prices from your provider's pricing page. Any currency works.")

    predict_view, improve_view = st.tabs(["Predict", "Improve a prompt"])
    with predict_view:
        predict_tab(artifact, chatbot_label, context_window, price_in, price_out)
    with improve_view:
        improve_tab(artifact, chatbot_label, price_in, price_out)

    with st.expander("How reliable is this?"):
        st.markdown(RELIABILITY_NOTES)


main()