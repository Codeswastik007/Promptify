"""Rewrite a messy prompt into clearer versions, and compare them with the original."""

import argparse
import re

from promptify.config import (
    DEFAULT_LLM_MODEL,
    MEANING_WARNING_SIMILARITY,
    REWRITE_MAX_NEW_TOKENS,
    REWRITE_TEMPERATURE,
)
from promptify.llm import OllamaError, cosine_similarity, embed, generate
from promptify.predict import UNKNOWN_CHATBOT, load_artifact, predict_output
from promptify.tokens import count_tokens

RULES = (
    "Keep the exact same meaning and topic. Do not add new requirements, facts or "
    "questions. Reply with the rewritten prompt only: no introduction, no "
    "explanation, no quotation marks."
)

# Each style is a name for the app plus the instructions we give the local model.
STYLES = [
    (
        "Clearer and structured",
        "You rewrite prompts that people send to AI assistants. "
        "Rewrite the prompt so it is clear and well organised: say what the task is, "
        "who or what it is for if that is implied, and, if it helps, how the answer "
        "should be organised. Use short bullet points if that makes it clearer. " + RULES,
    ),
    (
        "Short and to the point",
        "You rewrite prompts that people send to AI assistants. "
        "Rewrite the prompt as one short, clear request that asks for a brief answer, "
        "and include a sensible limit such as a number of sentences or bullet points. "
        + RULES,
    ),
]

# An unrelated prompt, used as a yardstick for how low a similarity score can go.
CONTROL_PROMPT = "What is a good recipe for chocolate cake?"

LABEL_PATTERN = re.compile(r"^\s*(rewritten|improved|revised|new)?\s*prompt\s*:\s*", re.IGNORECASE)
QUOTE_PAIRS = {('"', '"'), ("'", "'"), ("\u201c", "\u201d")}


def wrap_prompt(prompt):
    """Put the prompt between tags, so the model rewrites it instead of answering it."""
    return f"Rewrite the prompt between the tags.\n<prompt>\n{prompt}\n</prompt>"


def clean_rewrite(text):
    """Remove the extras that small models often add around a rewritten prompt."""
    cleaned = re.sub(r"</?prompt>", "", text, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    cleaned = LABEL_PATTERN.sub("", cleaned, count=1).strip()
    if len(cleaned) > 1 and (cleaned[0], cleaned[-1]) in QUOTE_PAIRS:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def make_candidates(prompt, model=DEFAULT_LLM_MODEL, generate_fn=generate):
    """Ask the local model for one rewrite per style, skipping empty or repeated ones."""
    candidates = []
    seen = {prompt.strip().lower()}

    for name, instructions in STYLES:
        reply = generate_fn(
            wrap_prompt(prompt),
            model=model,
            system=instructions,
            max_new_tokens=REWRITE_MAX_NEW_TOKENS,
            temperature=REWRITE_TEMPERATURE,
        )
        rewrite = clean_rewrite(reply["text"])
        if rewrite and rewrite.lower() not in seen:
            seen.add(rewrite.lower())
            candidates.append({"name": name, "prompt": rewrite})

    return candidates


def compare_versions(original, candidates, chatbot, artifact, embed_fn=embed, count_fn=count_tokens):
    """Predict the answer length for every version and check that the meaning is kept."""
    versions = [{"name": "Your original", "prompt": original}] + candidates
    vectors = embed_fn([version["prompt"] for version in versions])

    rows = []
    for version, vector in zip(versions, vectors):
        prediction = predict_output(version["prompt"], chatbot, artifact=artifact, count_fn=count_fn)
        similarity = cosine_similarity(vectors[0], vector)
        rows.append(
            {
                "name": version["name"],
                "prompt": version["prompt"],
                "prompt_tokens": prediction["prompt_tokens"],
                "output_tokens": prediction["output_tokens"],
                "output_low": prediction["output_low"],
                "output_high": prediction["output_high"],
                "total_tokens": prediction["total_tokens"],
                "similarity": similarity,
                "meaning_may_have_changed": similarity < MEANING_WARNING_SIMILARITY,
            }
        )

    original_total = rows[0]["total_tokens"]
    for row in rows:
        row["total_change_pct"] = (row["total_tokens"] - original_total) / original_total * 100
    return rows


def improve_prompt(prompt, chatbot=UNKNOWN_CHATBOT, model=DEFAULT_LLM_MODEL, artifact=None):
    """Rewrite `prompt` in a few ways and compare each version with the original."""
    if not prompt or not prompt.strip():
        raise ValueError("The prompt is empty.")
    if artifact is None:
        artifact = load_artifact()

    candidates = make_candidates(prompt, model)
    return compare_versions(prompt, candidates, chatbot, artifact)


def format_rows(rows):
    """Turn the comparison into readable text."""
    blocks = []
    for row in rows:
        blocks.append(
            f"=== {row['name']} ===\n"
            f"{row['prompt']}\n"
            f"Prompt: {row['prompt_tokens']} tokens | predicted answer: {row['output_tokens']} "
            f"({row['output_low']}-{row['output_high']}) | total: {row['total_tokens']} "
            f"({row['total_change_pct']:+.0f}% vs original) | meaning match: {row['similarity']:.2f}"
        )
    return "\n\n".join(blocks)


def main():
    parser = argparse.ArgumentParser(description="Rewrite a rough prompt and compare the versions.")
    parser.add_argument("prompt", help="The rough prompt, in quotes.")
    parser.add_argument("--chatbot", default=UNKNOWN_CHATBOT, help="Which chatbot will answer.")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL, help="Which Ollama model rewrites it.")
    args = parser.parse_args()

    try:
        print(f"Asking {args.model} for rewrites (this can take a minute or two)...")
        rows = improve_prompt(args.prompt, args.chatbot, args.model)
        vectors = embed([args.prompt, CONTROL_PROMPT])
    except (OllamaError, ValueError) as error:
        print(f"Error: {error}")
        return

    print()
    print(format_rows(rows))
    print()
    print(f"For scale: an unrelated prompt scores {cosine_similarity(vectors[0], vectors[1]):.2f} against yours.")
    print(f"Versions below {MEANING_WARNING_SIMILARITY} are flagged as possibly changing the meaning.")
    if len(rows) == 1:
        print("The model did not produce a usable rewrite this time. Try again.")


if __name__ == "__main__":
    main()