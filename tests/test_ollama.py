import json

import httpx
import pytest

from opsmind.generation.base import GenerationError, Message
from opsmind.generation.ollama import OllamaGenerator

QUESTION = [Message(role="user", content="How many leave days?")]


def ollama_reply(**overrides) -> dict:
    """A reply shaped like Ollama's /api/chat response."""
    reply = {
        "model": "test-model",
        "message": {"role": "assistant", "content": "  Twenty days [S1].  "},
        "done": True,
        "done_reason": "stop",
        "total_duration": 2_500_000_000,
        "prompt_eval_count": 120,
        "eval_count": 6,
    }
    reply.update(overrides)
    return reply


def generator_answering(handler, **kwargs) -> OllamaGenerator:
    return OllamaGenerator("test-model", transport=httpx.MockTransport(handler), **kwargs)


def test_sends_the_messages_and_explicit_settings():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        sent["path"] = request.url.path
        return httpx.Response(200, json=ollama_reply())

    generator_answering(handler).generate(QUESTION, max_tokens=50)

    assert sent["path"] == "/api/chat"
    assert sent["model"] == "test-model"
    assert sent["stream"] is False
    assert sent["messages"] == [{"role": "user", "content": "How many leave days?"}]
    assert sent["options"] == {
        "temperature": 0.0,
        "seed": 0,
        "repeat_penalty": 1.0,
        "num_ctx": 4096,
        "num_predict": 50,
    }


def test_reads_the_reply_and_its_statistics():
    result = generator_answering(lambda r: httpx.Response(200, json=ollama_reply())).generate(
        QUESTION, max_tokens=50
    )
    assert result.text == "Twenty days [S1]."
    assert result.model == "test-model"
    assert (result.prompt_tokens, result.output_tokens) == (120, 6)
    assert result.seconds == pytest.approx(2.5)
    assert result.hit_token_limit is False
    assert result.settings["repeat_penalty"] == 1.0


def test_reports_when_the_answer_was_cut_off_by_the_token_limit():
    reply = ollama_reply(done_reason="length")
    result = generator_answering(lambda r: httpx.Response(200, json=reply)).generate(QUESTION)
    assert result.hit_token_limit is True


def test_prompt_too_close_to_the_context_limit_is_refused():
    reply = ollama_reply(prompt_eval_count=4000)
    generator = generator_answering(lambda r: httpx.Response(200, json=reply))
    with pytest.raises(GenerationError, match="cut off"):
        generator.generate(QUESTION, max_tokens=200)


def test_missing_model_explains_how_to_download_it():
    generator = generator_answering(lambda r: httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(GenerationError, match="ollama pull test-model"):
        generator.generate(QUESTION)


def test_server_not_running_gives_a_clear_message():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(GenerationError, match="Is the Ollama app running"):
        generator_answering(refuse).generate(QUESTION)


def test_other_server_errors_are_reported():
    generator = generator_answering(lambda r: httpx.Response(500, text="out of memory"))
    with pytest.raises(GenerationError, match="HTTP 500: out of memory"):
        generator.generate(QUESTION)


@pytest.mark.parametrize("max_tokens", [0, -5, True])
def test_invalid_max_tokens_is_rejected(max_tokens):
    generator = generator_answering(lambda r: httpx.Response(200, json=ollama_reply()))
    with pytest.raises(ValueError, match="max_tokens"):
        generator.generate(QUESTION, max_tokens=max_tokens)


def test_at_least_one_message_is_required():
    generator = generator_answering(lambda r: httpx.Response(200, json=ollama_reply()))
    with pytest.raises(ValueError, match="message"):
        generator.generate([])


def test_asks_ollama_to_keep_the_model_loaded():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json=ollama_reply())

    result = generator_answering(handler, keep_alive="45m").generate(QUESTION)
    assert sent["keep_alive"] == "45m"
    assert result.settings["keep_alive"] == "45m"


def test_reports_where_the_time_went():
    reply = ollama_reply(
        load_duration=500_000_000, prompt_eval_duration=1_200_000_000, eval_duration=800_000_000
    )
    result = generator_answering(lambda r: httpx.Response(200, json=reply)).generate(QUESTION)
    assert result.load_seconds == pytest.approx(0.5)
    assert result.prompt_seconds == pytest.approx(1.2)
    assert result.output_seconds == pytest.approx(0.8)


def streamed_reply(*pieces: str, **final_overrides) -> bytes:
    """Ollama's streamed format: one JSON object per line, statistics on the last one."""
    lines = [
        {"message": {"role": "assistant", "content": piece}, "done": False} for piece in pieces
    ]
    final = ollama_reply(**final_overrides)
    final["message"]["content"] = ""
    lines.append(final)
    return b"\n".join(json.dumps(line).encode() for line in lines) + b"\n"


def test_streaming_passes_on_each_piece_and_returns_the_whole_answer():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, content=streamed_reply("Twenty ", "days ", "[S1]."))

    received = []
    result = generator_answering(handler).generate(QUESTION, on_text=received.append)

    assert sent["stream"] is True
    assert received == ["Twenty ", "days ", "[S1]."]
    assert result.text == "Twenty days [S1]."
    assert (result.prompt_tokens, result.output_tokens) == (120, 6)


def test_streaming_reports_a_missing_model():
    generator = generator_answering(lambda r: httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(GenerationError, match="ollama pull test-model"):
        generator.generate(QUESTION, on_text=lambda piece: None)


def test_streaming_reports_an_error_in_the_middle_of_a_reply():
    body = b'{"message": {"content": "Twen"}, "done": false}\n{"error": "model crashed"}\n'
    generator = generator_answering(lambda r: httpx.Response(200, content=body))
    with pytest.raises(GenerationError, match="model crashed"):
        generator.generate(QUESTION, on_text=lambda piece: None)


def test_streaming_without_final_statistics_is_an_error():
    body = b'{"message": {"content": "Twenty days"}, "done": false}\n'
    generator = generator_answering(lambda r: httpx.Response(200, content=body))
    with pytest.raises(GenerationError, match="final statistics"):
        generator.generate(QUESTION, on_text=lambda piece: None)


def test_preload_asks_ollama_to_load_the_model_without_a_question():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"done": True, "done_reason": "load"})

    generator_answering(handler).preload()
    assert sent == {"model": "test-model", "messages": [], "keep_alive": "30m"}


def test_preload_explains_when_ollama_is_not_running():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(GenerationError, match="Is the Ollama app running"):
        generator_answering(refuse).preload()


# ---- Needs the Ollama app running with the model downloaded. ----


@pytest.mark.ollama
def test_real_ollama_follows_a_simple_instruction():
    generator = OllamaGenerator("qwen2.5:3b")
    messages = [
        Message(role="system", content="Reply with exactly one word."),
        Message(role="user", content="Say the word READY."),
    ]
    result = generator.generate(messages, max_tokens=10)
    assert "READY" in result.text.upper()
    assert result.output_tokens > 0
    generator.close()
