"""What every text generator promises, whichever model or server is behind it."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Generation:
    """A model's reply, plus what is needed to audit or reproduce it.

    ``seconds`` is the model's total time. It is split into loading the model
    into memory, reading the prompt and writing the answer, when the server
    reports them (0.0 otherwise).
    """

    text: str
    model: str
    prompt_tokens: int
    output_tokens: int
    seconds: float
    hit_token_limit: bool
    settings: dict[str, float | int | str] = field(default_factory=dict)
    load_seconds: float = 0.0
    prompt_seconds: float = 0.0
    output_seconds: float = 0.0


# Called with each new piece of text as the model writes it.
TextCallback = Callable[[str], None]


class Generator(Protocol):
    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        on_text: TextCallback | None = None,
    ) -> Generation: ...


class GenerationError(RuntimeError):
    """The model could not produce a reply, for example because its server is not running."""
