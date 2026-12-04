"""What every text generator promises, whichever model or server is behind it."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Generation:
    """A model's reply, plus what is needed to audit or reproduce it."""

    text: str
    model: str
    prompt_tokens: int
    output_tokens: int
    seconds: float
    hit_token_limit: bool
    settings: dict[str, float | int] = field(default_factory=dict)


class Generator(Protocol):
    def generate(self, messages: Sequence[Message], *, max_tokens: int) -> Generation: ...


class GenerationError(RuntimeError):
    """The model could not produce a reply, for example because its server is not running."""
