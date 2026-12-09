"""Generate text with a hosted model through an OpenAI-compatible chat API.

Groq is the first service used (its free tier, for the synthetic documents only).
Any server that speaks the same API (a company's own model server, for example)
works by changing the address, model and key in the settings.

What leaves the machine: the system prompt, the retrieved passages and the
question. Never point this at real company documents unless the service's data
terms have been approved. Every request is first checked by a ``PayloadGuard``
(``opsmind.security``); the generator cannot be created without one.
"""

import time
from collections.abc import Callable, Sequence
from urllib.parse import urlparse

import httpx

from opsmind.generation.base import Generation, GenerationError, Message, TextCallback
from opsmind.security import PayloadGuard

# Waiting longer than this for a rate limit is pointless in an interactive tool.
MAX_WAIT_SECONDS = 60.0


class OpenAICompatibleGenerator:
    """Calls ``POST {base_url}/chat/completions`` with fixed, explicit decoding settings.

    Rate limits (HTTP 429) and temporary server errors (5xx) are retried after
    the wait the server asks for (``retry-after``), at most ``max_retries`` times.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 60.0,
        reasoning_effort: str | None = None,
        max_retries: int = 4,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        payload_guard: PayloadGuard,
    ) -> None:
        if not isinstance(payload_guard, PayloadGuard):
            raise GenerationError("A hosted model needs a PayloadGuard (opsmind.security).")
        if not api_key:
            raise GenerationError(
                "No API key is set for the hosted model. Put OPSMIND_LLM_API_KEY=... "
                "in your .env file (it is ignored by Git)."
            )
        self.model = model
        self.payload_guard = payload_guard
        self.external = True  # always: passages leave this machine
        self.base_url = base_url.rstrip("/")
        self.host = urlparse(self.base_url).hostname or self.base_url
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self._sleep = sleep
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def decoding_settings(self, max_tokens: int) -> dict[str, float | int | str]:
        settings: dict[str, float | int | str] = {
            "temperature": 0.0,
            "seed": 0,
            "max_completion_tokens": max_tokens,
        }
        if self.reasoning_effort:
            settings["reasoning_effort"] = self.reasoning_effort
        return settings

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        on_text: TextCallback | None = None,
    ) -> Generation:
        """Return the model's reply. The whole reply arrives at once (no streaming)."""
        if not messages:
            raise ValueError("At least one message is required.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive whole number.")
        settings = self.decoding_settings(max_tokens)
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            **settings,
        }
        # The last check before the request: the exact message text that would be sent.
        self.payload_guard.check(
            [message["content"] for message in payload["messages"]], destination=self.host
        )
        started = time.perf_counter()
        reply = self._post("/chat/completions", payload)
        try:
            choice = reply["choices"][0]
            text = choice["message"].get("content") or ""
            usage = reply.get("usage", {})
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise GenerationError(f"{self.host} sent a reply without an answer.") from error
        text = text.strip()
        if on_text is not None and text:
            on_text(text)
        return Generation(
            text=text,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            seconds=float(usage.get("total_time", time.perf_counter() - started)),
            hit_token_limit=choice.get("finish_reason") == "length",
            settings={**settings, "host": self.host, **_served(reply)},
            prompt_seconds=float(usage.get("prompt_time", 0.0)),
            output_seconds=float(usage.get("completion_time", 0.0)),
        )

    def preload(self) -> None:
        """Check the address, key and model before the first question."""
        reply = self._get("/models")
        available = {m.get("id") for m in reply.get("data", []) if isinstance(m, dict)}
        if self.model not in available:
            raise GenerationError(
                f"{self.host} does not offer a model named {self.model!r}. "
                "Check OPSMIND_LLM_MODEL; the service lists its models at GET /models."
            )

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str) -> dict:
        return self._request("GET", path, None)

    def _post(self, path: str, payload: dict) -> dict:
        return self._request("POST", path, payload)

    def _request(self, method: str, path: str, payload: dict | None) -> dict:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.request(method, path, json=payload)
            except httpx.ConnectError as error:
                raise GenerationError(
                    f"Cannot reach {self.host}. Check the internet connection and "
                    "OPSMIND_LLM_BASE_URL."
                ) from error
            except httpx.TimeoutException as error:
                raise GenerationError(
                    f"{self.host} did not answer within the time limit."
                ) from error
            if response.status_code == 200:
                return response.json()
            retryable = response.status_code == 429 or response.status_code >= 500
            if retryable and attempt < self.max_retries:
                self._sleep(_wait_seconds(response, attempt))
                continue
            self._raise_for(response)
        raise AssertionError("unreachable")  # the loop always returns or raises

    def _raise_for(self, response: httpx.Response) -> None:
        status = response.status_code
        if status == 401:
            raise GenerationError(
                f"{self.host} rejected the API key (HTTP 401). Check OPSMIND_LLM_API_KEY in .env."
            )
        if status == 404:
            raise GenerationError(
                f"{self.host} has no model named {self.model!r} (HTTP 404). "
                "Check OPSMIND_LLM_MODEL."
            )
        if status == 429:
            raise GenerationError(
                f"{self.host} is still rate limiting after {self.max_retries} retries "
                f"(HTTP 429): {_short(response.text)}"
            )
        raise GenerationError(f"{self.host} returned HTTP {status}: {_short(response.text)}")


def _served(reply: dict) -> dict:
    """What the service says actually answered: model version and backend fingerprint."""
    served = {}
    if isinstance(reply.get("model"), str):
        served["served_model"] = reply["model"]
    if isinstance(reply.get("system_fingerprint"), str):
        served["system_fingerprint"] = reply["system_fingerprint"]
    return served


def _wait_seconds(response: httpx.Response, attempt: int) -> float:
    """The server's ``retry-after`` if given, else 2, 4, 8 ... seconds."""
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        wait = 2.0 ** (attempt + 1)
    return min(max(wait, 0.5), MAX_WAIT_SECONDS)


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + " ..."
