"""The Promptify web app: type a prompt, see how long the answer will probably be."""

import streamlit as st

from promptify.app_helpers import chatbot_choices, chatbot_from_label, make_range_chart
from promptify.config import DEFAULT_CONTEXT_WINDOW
from promptify.predict import estimate_cost, load_artifact, predict_output
from promptify.tokens import context_usage_percent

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
"""


def show_prediction(prediction, cutoff, context_window, price_in, price_out):
    """Show the numbers, the chart, the cost and any warnings for one prediction."""
    col_prompt, col_answer, col_total = st.columns(3)
    col_prompt.metric("Your prompt", f"{prediction['prompt_tokens']:,} tokens")
    col_answer.metric("Predicted answer", f"{prediction['output_tokens']:,} tokens")
    col_total.metric("Total", f"{prediction['total_tokens']:,} tokens")

    st.write(
        f"The answer will usually be between **{prediction['output_low']:,}** and "
        f"**{prediction['output_high']:,}** tokens "
        f"({prediction['range_coverage']:.0%} of the time)."
    )
    st.pyplot(make_range_chart(prediction, cutoff))

    percent = context_usage_percent(prediction["total_tokens"], context_window)
    st.write(f"That uses about **{percent:.2f}%** of a {context_window:,}-token context window.")

    if price_in > 0 or price_out > 0:
        cost = estimate_cost(prediction, price_in, price_out)
        col_low, col_expected, col_high = st.columns(3)
        col_low.metric("Cost, low end", f"{cost['cost_low']:.5f}")
        col_expected.metric("Cost, expected", f"{cost['cost']:.5f}")
        col_high.metric("Cost, high end", f"{cost['cost_high']:.5f}")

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


def main():
    st.set_page_config(page_title="Promptify")
    st.title("Promptify")
    st.caption("Predict how long an LLM's answer will be, before you send the prompt.")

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

    prompt = st.text_area(
        "Your prompt",
        height=200,
        placeholder="Type or paste the prompt you plan to send...",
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
        show_prediction(
            prediction,
            artifact["likely_cutoff_tokens"],
            context_window,
            price_in,
            price_out,
        )

    with st.expander("How reliable is this?"):
        st.markdown(RELIABILITY_NOTES)


main()