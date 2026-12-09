"""Generate text with a model served by a local Ollama app."""

import json
from collections.abc import Sequence

import httpx

from opsmind.generation.base import Generation, GenerationError, Message, TextCallback
from opsmind.security import PayloadGuard, is_local_url

NANOSECONDS = 1_000_000_000


class OllamaGenerator:
    """Calls Ollama's chat endpoint with fixed, explicit decoding settings.

    Every setting that changes the output is stated here instead of relying on
    Ollama's defaults. In particular Ollama's default repetition penalty (1.1)
    discourages repeating words already in the prompt, which works against
    quoting the policy text, so it is set to 1.0.

    ``keep_alive`` tells Ollama how long to keep the model in memory after a
    request. Ollama's default is 5 minutes; reloading it afterwards costs
    several seconds on a CPU.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        context_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        keep_alive: str = "30m",
        transport: httpx.BaseTransport | None = None,
        payload_guard: PayloadGuard | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        # An Ollama server on another host receives the passages just like a hosted API.
        self.external = not is_local_url(self.base_url)
        if self.external and not isinstance(payload_guard, PayloadGuard):
            raise GenerationError(
                f"{self.base_url} is not on this machine; passages sent there need a "
                "PayloadGuard (opsmind.security)."
            )
        self.payload_guard = payload_guard
        self.context_tokens = context_tokens
        self.keep_alive = keep_alive
        self._client = httpx.Client(
            base_url=self.base_url, timeout=timeout_seconds, transport=transport
        )

    def decoding_settings(self, max_tokens: int) -> dict[str, float | int]:
        return {
            "temperature": 0.0,
            "seed": 0,
            "repeat_penalty": 1.0,
            "num_ctx": self.context_tokens,
            "num_predict": max_tokens,
        }

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        on_text: TextCallback | None = None,
    ) -> Generation:
        """Return the model's reply. With ``on_text``, pass on each piece as it is written."""
        if not messages:
            raise ValueError("At least one message is required.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive whole number.")

        settings = self.decoding_settings(max_tokens)
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": on_text is not None,
            "keep_alive": self.keep_alive,
            "options": settings,
        }
        if self.payload_guard is not None:
            self.payload_guard.check(
                [message["content"] for message in payload["messages"]], destination=self.base_url
            )
        try:
            if on_text is None:
                response = self._client.post("/api/chat", json=payload)
                self._check_status(response)
                final = response.json()
                text = final["message"]["content"]
            else:
                text, final = self._stream(payload, on_text)
        except httpx.ConnectError as error:
            raise GenerationError(
                f"Cannot reach Ollama at {self.base_url}. Is the Ollama app running?"
            ) from error
        except httpx.TimeoutException as error:
            raise GenerationError("Ollama did not answer within the time limit.") from error

        prompt_tokens = int(final.get("prompt_eval_count", 0))
        # Ollama silently drops the start of prompts that do not fit; refuse instead.
        if prompt_tokens + max_tokens > self.context_tokens:
            raise GenerationError(
                f"The prompt used {prompt_tokens} tokens; with {max_tokens} for the answer it "
                f"exceeds the {self.context_tokens}-token context, so part of it may have been "
                "cut off. Use fewer or shorter passages."
            )
        return Generation(
            text=text.strip(),
            model=self.model,
            prompt_tokens=prompt_tokens,
            output_tokens=int(final.get("eval_count", 0)),
            seconds=_seconds(final, "total_duration"),
            hit_token_limit=final.get("done_reason") == "length",
            settings={**settings, "keep_alive": self.keep_alive},
            load_seconds=_seconds(final, "load_duration"),
            prompt_seconds=_seconds(final, "prompt_eval_duration"),
            output_seconds=_seconds(final, "eval_duration"),
        )

    def model_digest(self) -> str | None:
        """The digest of the model's weights; a tag such as qwen2.5:3b can be re-pulled."""
        try:
            response = self._client.get("/api/tags")
            self._check_status(response)
            models = response.json().get("models", [])
        except (httpx.HTTPError, GenerationError, ValueError, AttributeError):
            return None
        for entry in models:
            if isinstance(entry, dict) and self.model in (entry.get("name"), entry.get("model")):
                digest = entry.get("digest")
                return digest if isinstance(digest, str) else None
        return None

    def preload(self) -> None:
        """Ask Ollama to load the model now, so the first question does not wait for it."""
        payload = {"model": self.model, "messages": [], "keep_alive": self.keep_alive}
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as error:
            raise GenerationError(
                f"Cannot reach Ollama at {self.base_url}. Is the Ollama app running?"
            ) from error
        except httpx.TimeoutException as error:
            raise GenerationError("Ollama did not load the model within the time limit.") from error
        self._check_status(response)

    def _stream(self, payload: dict, on_text: TextCallback) -> tuple[str, dict]:
        """Read Ollama's reply line by line; each line is a JSON piece, the last has statistics."""
        pieces: list[str] = []
        with self._client.stream("POST", "/api/chat", json=payload) as response:
            if response.status_code != 200:
                response.read()
                self._check_status(response)
            for line in response.iter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise GenerationError(f"Ollama stopped with an error: {chunk['error']}")
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    pieces.append(piece)
                    on_text(piece)
                if chunk.get("done"):
                    return "".join(pieces), chunk
        raise GenerationError("Ollama ended the reply without its final statistics.")

    def _check_status(self, response: httpx.Response) -> None:
        if response.status_code == 404:
            raise GenerationError(
                f"Ollama has no model named {self.model!r}. Download it with: "
                f"ollama pull {self.model}"
            )
        if response.status_code != 200:
            raise GenerationError(f"Ollama returned HTTP {response.status_code}: {response.text}")

    def close(self) -> None:
        self._client.close()


def _seconds(reply: dict, key: str) -> float:
    return int(reply.get(key, 0)) / NANOSECONDS
