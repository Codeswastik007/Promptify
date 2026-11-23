"""Talk to a local language model through Ollama."""

import argparse

import numpy as np
import requests

from promptify.config import (
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
    EMBEDDING_MODEL,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_URL,
)
from promptify.tokens import count_tokens

NOT_RUNNING_MESSAGE = (
    "Cannot reach Ollama. Start the Ollama app (or run `ollama serve`) and try again."
)


class OllamaError(Exception):
    """Raised when Ollama cannot be reached or reports a problem."""


def _post(path, payload, timeout=LLM_TIMEOUT_SECONDS):
    """Send a JSON request to Ollama and return its JSON answer."""
    try:
        response = requests.post(f"{OLLAMA_URL}{path}", json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as error:
        raise OllamaError(NOT_RUNNING_MESSAGE) from error
    except requests.exceptions.Timeout as error:
        raise OllamaError(
            f"Ollama did not answer within {timeout} seconds. "
            "The model may be too big for this computer; try a smaller one."
        ) from error

    if response.status_code == 404:
        model = payload.get("model")
        raise OllamaError(f"Ollama does not have the model '{model}'. Run `ollama pull {model}`.")
    if not response.ok:
        raise OllamaError(f"Ollama returned an error ({response.status_code}): {response.text}")
    return response.json()


def list_models():
    """Return the names of the models installed in Ollama."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    except requests.exceptions.RequestException as error:
        raise OllamaError(NOT_RUNNING_MESSAGE) from error
    return [model["name"] for model in response.json().get("models", [])]


def parse_chat_response(data, model):
    """Turn Ollama's reply into a simple dictionary.

    Ollama reports durations in nanoseconds, so we divide by a billion to get seconds.
    """
    output_tokens = data.get("eval_count", 0)
    generating_seconds = data.get("eval_duration", 0) / 1e9
    speed = output_tokens / generating_seconds if generating_seconds > 0 else 0.0

    return {
        "text": data["message"]["content"],
        "model": model,
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": output_tokens,
        "seconds": data.get("total_duration", 0) / 1e9,
        "tokens_per_second": speed,
        "was_cut_off": data.get("done_reason") == "length",
    }


def generate(
    prompt,
    model=DEFAULT_LLM_MODEL,
    system=None,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    temperature=0.7,
):
    """Send a prompt to the local model and return its answer with the real token counts."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    data = _post(
        "/api/chat",
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_new_tokens},
        },
    )
    return parse_chat_response(data, model)


def embed(texts, model=EMBEDDING_MODEL):
    """Turn texts into lists of numbers (embeddings). Similar meanings give similar numbers."""
    if isinstance(texts, str):
        texts = [texts]
    data = _post("/api/embed", {"model": model, "input": texts})
    return data["embeddings"]


def cosine_similarity(vector_a, vector_b):
    """How alike two embeddings are: 1 means the same direction, 0 unrelated, -1 opposite."""
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)
    size = np.linalg.norm(a) * np.linalg.norm(b)
    if size == 0:
        return 0.0
    return float(a @ b / size)


def main():
    parser = argparse.ArgumentParser(description="Send a prompt to the local model.")
    parser.add_argument("prompt", help="The prompt text, in quotes.")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL, help="Which Ollama model to use.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = parser.parse_args()

    try:
        print("Models installed in Ollama:", ", ".join(list_models()))
        print(f"Asking {args.model} (the first call also loads the model, so it can be slow)...")
        result = generate(args.prompt, args.model, max_new_tokens=args.max_new_tokens)
    except OllamaError as error:
        print(f"Error: {error}")
        return

    print()
    print(result["text"])
    print()
    print(f"Prompt tokens ({args.model} count): {result['input_tokens']}")
    print(
        f"Answer tokens ({args.model} count): {result['output_tokens']}, "
        f"Promptify's tokenizer counts {count_tokens(result['text'])} for the same text"
    )
    print(f"Speed: {result['tokens_per_second']:.1f} tokens per second, {result['seconds']:.1f} seconds in total")
    if result["was_cut_off"]:
        print("Note: the answer hit the token limit and was cut off.")


if __name__ == "__main__":
    main()