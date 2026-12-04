"""Generate text with a model served by a local Ollama app."""

from collections.abc import Sequence

import httpx

from opsmind.generation.base import Generation, GenerationError, Message

NANOSECONDS = 1_000_000_000


class OllamaGenerator:
    """Calls Ollama's chat endpoint with fixed, explicit decoding settings.

    Every setting that changes the output is stated here instead of relying on
    Ollama's defaults. In particular Ollama's default repetition penalty (1.1)
    discourages repeating words already in the prompt, which works against
    quoting the policy text, so it is set to 1.0.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        context_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.context_tokens = context_tokens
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

    def generate(self, messages: Sequence[Message], *, max_tokens: int = 256) -> Generation:
        if not messages:
            raise ValueError("At least one message is required.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive whole number.")

        settings = self.decoding_settings(max_tokens)
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": settings,
        }
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as error:
            raise GenerationError(
                f"Cannot reach Ollama at {self.base_url}. Is the Ollama app running?"
            ) from error
        except httpx.TimeoutException as error:
            raise GenerationError("Ollama did not answer within the time limit.") from error

        if response.status_code == 404:
            raise GenerationError(
                f"Ollama has no model named {self.model!r}. Download it with: "
                f"ollama pull {self.model}"
            )
        if response.status_code != 200:
            raise GenerationError(f"Ollama returned HTTP {response.status_code}: {response.text}")

        body = response.json()
        prompt_tokens = int(body.get("prompt_eval_count", 0))
        output_tokens = int(body.get("eval_count", 0))
        # Ollama silently drops the start of prompts that do not fit; refuse instead.
        if prompt_tokens + max_tokens > self.context_tokens:
            raise GenerationError(
                f"The prompt used {prompt_tokens} tokens; with {max_tokens} for the answer it "
                f"exceeds the {self.context_tokens}-token context, so part of it may have been "
                "cut off. Use fewer or shorter passages."
            )
        return Generation(
            text=body["message"]["content"].strip(),
            model=self.model,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            seconds=int(body.get("total_duration", 0)) / NANOSECONDS,
            hit_token_limit=body.get("done_reason") == "length",
            settings=settings,
        )

    def close(self) -> None:
        self._client.close()
