"""The hosted-model backend, with httpx.MockTransport standing in for the service."""

import json

import httpx
import pytest

from opsmind.generation.base import GenerationError, Message
from opsmind.generation.openai_compatible import OpenAICompatibleGenerator
from opsmind.security import PayloadGuard

# These tests send only the fixed messages below, no document passages.
NO_DOCUMENTS = PayloadGuard.unchecked("unit tests send no document text")

MESSAGES = [Message("system", "Be brief."), Message("user", "How many days?")]


def reply(text="Employees receive 20 days.", finish="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": finish}
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 8,
                "total_time": 0.4,
                "prompt_time": 0.1,
                "completion_time": 0.3,
            },
        },
    )


def make(handler, **kwargs):
    waits = []
    generator = OpenAICompatibleGenerator(
        "qwen/qwen3.8-27b",
        base_url="https://api.example.test/openai/v1/",
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
        sleep=waits.append,
        payload_guard=NO_DOCUMENTS,
        **kwargs,
    )
    return generator, waits


def test_sends_explicit_settings_and_reads_the_answer():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return reply()

    generator, _ = make(handler, reasoning_effort="none")
    pieces = []
    generation = generator.generate(MESSAGES, max_tokens=200, on_text=pieces.append)
    assert seen["url"] == "https://api.example.test/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-key"
    assert seen["body"] == {
        "model": "qwen/qwen3.8-27b",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "How many days?"},
        ],
        "temperature": 0.0,
        "seed": 0,
        "max_completion_tokens": 200,
        "reasoning_effort": "none",
    }
    assert generation.text == "Employees receive 20 days."
    assert (generation.prompt_tokens, generation.output_tokens) == (120, 8)
    assert (generation.seconds, generation.output_seconds) == (0.4, 0.3)
    assert generation.settings["host"] == "api.example.test"
    assert "secret-key" not in json.dumps(generation.settings)
    assert pieces == ["Employees receive 20 days."]
    assert not generation.hit_token_limit


def test_no_reasoning_effort_is_sent_unless_set_and_a_cut_off_reply_is_reported():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply("Employees", finish="length")

    generator, _ = make(handler)
    assert generator.generate(MESSAGES, max_tokens=5).hit_token_limit
    assert "reasoning_effort" not in bodies[0]


def test_rate_limits_are_retried_after_the_wait_the_service_asks_for():
    answers = iter(
        [
            httpx.Response(429, headers={"retry-after": "3"}, text="slow down"),
            httpx.Response(503, text="busy"),
            reply(),
        ]
    )
    generator, waits = make(lambda request: next(answers))
    assert generator.generate(MESSAGES).text == "Employees receive 20 days."
    assert waits == [3.0, 4.0]  # retry-after, then 2 ** 2 for the second attempt


def test_giving_up_after_the_retries_names_the_service():
    generator, waits = make(lambda request: httpx.Response(429, text="limit"), max_retries=2)
    with pytest.raises(GenerationError, match="api.example.test is still rate limiting"):
        generator.generate(MESSAGES)
    assert len(waits) == 2


def test_waits_are_capped():
    answers = iter([httpx.Response(429, headers={"retry-after": "3600"}), reply()])
    generator, waits = make(lambda request: next(answers))
    generator.generate(MESSAGES)
    assert waits == [60.0]


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "rejected the API key"), (404, "no model named"), (400, "returned HTTP 400")],
)
def test_clear_errors_without_retrying(status, message):
    generator, waits = make(lambda request: httpx.Response(status, text="bad"))
    with pytest.raises(GenerationError, match=message):
        generator.generate(MESSAGES)
    assert waits == []


def test_a_missing_key_is_reported_before_any_request():
    with pytest.raises(GenerationError, match="OPSMIND_LLM_API_KEY"):
        OpenAICompatibleGenerator(
            "m", base_url="https://x.test", api_key="", payload_guard=NO_DOCUMENTS
        )


def test_unreachable_service():
    def handler(request):
        raise httpx.ConnectError("no route", request=request)

    generator, _ = make(handler)
    with pytest.raises(GenerationError, match="Cannot reach api.example.test"):
        generator.generate(MESSAGES)


def test_a_reply_without_choices_is_an_error():
    generator, _ = make(lambda request: httpx.Response(200, json={"usage": {}}))
    with pytest.raises(GenerationError, match="without an answer"):
        generator.generate(MESSAGES)


def test_preload_checks_that_the_model_is_offered():
    models = {"data": [{"id": "qwen/qwen3.8-27b"}, {"id": "openai/gpt-oss-20b"}]}
    generator, _ = make(lambda request: httpx.Response(200, json=models))
    generator.preload()
    other, _ = make(lambda request: httpx.Response(200, json={"data": [{"id": "x"}]}))
    with pytest.raises(GenerationError, match="does not offer a model named"):
        other.preload()


@pytest.mark.hosted
def test_the_real_service_answers_with_the_configured_model():
    from opsmind.cli import make_generator
    from opsmind.config import Settings

    settings = Settings(answer_backend="openai_compatible")
    generator = make_generator(settings, NO_DOCUMENTS)  # one fixed sentence, no documents
    try:
        generator.preload()
        generation = generator.generate(
            [Message("user", "Reply with exactly the word: ready")], max_tokens=20
        )
    finally:
        generator.close()
    assert "ready" in generation.text.lower()
    assert generation.prompt_tokens > 0
