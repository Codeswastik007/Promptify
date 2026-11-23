"""Tests for promptify.llm. Ollama is faked, so no model or internet is needed."""

from unittest.mock import patch

import pytest
import requests

from promptify.llm import (
    OllamaError,
    cosine_similarity,
    embed,
    generate,
    list_models,
    parse_chat_response,
)


class FakeResponse:
    """Stands in for the object that requests gives back."""

    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = str(data)

    def json(self):
        return self._data


CHAT_REPLY = {
    "message": {"role": "assistant", "content": "Hello!"},
    "done": True,
    "done_reason": "stop",
    "total_duration": 4_000_000_000,
    "prompt_eval_count": 11,
    "eval_count": 100,
    "eval_duration": 2_000_000_000,
}


def test_parse_chat_response_converts_nanoseconds_and_computes_speed():
    result = parse_chat_response(CHAT_REPLY, "some-model")

    assert result["text"] == "Hello!"
    assert result["input_tokens"] == 11
    assert result["output_tokens"] == 100
    assert result["seconds"] == 4.0
    assert result["tokens_per_second"] == 50.0
    assert result["was_cut_off"] is False


def test_parse_chat_response_flags_answers_that_hit_the_limit():
    cut_off = {**CHAT_REPLY, "done_reason": "length"}

    assert parse_chat_response(cut_off, "some-model")["was_cut_off"] is True


def test_parse_chat_response_survives_missing_numbers():
    result = parse_chat_response({"message": {"content": "Hi"}}, "some-model")

    assert result["output_tokens"] == 0
    assert result["tokens_per_second"] == 0.0


def test_generate_sends_the_right_request():
    with patch("promptify.llm.requests.post", return_value=FakeResponse(CHAT_REPLY)) as post:
        result = generate("Say hi", model="some-model", system="Be brief.", max_new_tokens=50)

    sent = post.call_args.kwargs["json"]
    assert sent["model"] == "some-model"
    assert sent["stream"] is False
    assert sent["options"]["num_predict"] == 50
    assert [message["role"] for message in sent["messages"]] == ["system", "user"]
    assert result["text"] == "Hello!"


def test_generate_without_a_system_message_sends_only_the_user_message():
    with patch("promptify.llm.requests.post", return_value=FakeResponse(CHAT_REPLY)) as post:
        generate("Say hi")

    sent = post.call_args.kwargs["json"]
    assert [message["role"] for message in sent["messages"]] == ["user"]


def test_ollama_not_running_gives_a_helpful_error():
    with patch("promptify.llm.requests.post", side_effect=requests.exceptions.ConnectionError):
        with pytest.raises(OllamaError):
            generate("Say hi")


def test_unknown_model_tells_you_to_pull_it():
    with patch("promptify.llm.requests.post", return_value=FakeResponse({"error": "no"}, 404)):
        with pytest.raises(OllamaError) as problem:
            generate("Say hi", model="missing-model")

    assert "ollama pull missing-model" in str(problem.value)


def test_embed_wraps_a_single_text_in_a_list():
    reply = FakeResponse({"embeddings": [[0.1, 0.2, 0.3]]})
    with patch("promptify.llm.requests.post", return_value=reply) as post:
        vectors = embed("hello")

    assert post.call_args.kwargs["json"]["input"] == ["hello"]
    assert vectors == [[0.1, 0.2, 0.3]]


def test_list_models_returns_the_names():
    reply = FakeResponse({"models": [{"name": "qwen2.5:7b-instruct"}, {"name": "nomic-embed-text:latest"}]})
    with patch("promptify.llm.requests.get", return_value=reply):
        names = list_models()

    assert names == ["qwen2.5:7b-instruct", "nomic-embed-text:latest"]


def test_cosine_similarity():
    assert abs(cosine_similarity([1, 0], [2, 0]) - 1.0) < 1e-9
    assert abs(cosine_similarity([1, 0], [0, 5])) < 1e-9
    assert abs(cosine_similarity([1, 0], [-3, 0]) + 1.0) < 1e-9
    assert cosine_similarity([0, 0], [1, 1]) == 0.0