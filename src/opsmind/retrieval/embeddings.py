"""Turn text into normalized vectors with a pinned sentence-transformers model."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# The exact model commit, so results stay reproducible if the model is updated upstream.
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class Embedder:
    """Encode documents and questions with the same model.

    Texts longer than the model's token limit are rejected instead of being cut
    short silently: a truncated chunk would be searched without its later
    sentences, and nobody would notice.
    """

    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def load(cls, cache_dir: Path | None = None, *, allow_download: bool = True) -> Self:
        """Load the pinned model on the CPU.

        The local copy is tried first, which avoids contacting Hugging Face on
        every start. It is downloaded only if missing and ``allow_download`` is True.
        """
        # Imported here because it takes a few seconds; tests with a fake model skip it.
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()

        def build(local_only: bool) -> Any:
            return SentenceTransformer(
                MODEL_NAME,
                revision=MODEL_REVISION,
                device="cpu",
                cache_folder=str(cache_dir) if cache_dir else None,
                local_files_only=local_only,
                trust_remote_code=False,
            )

        try:
            return cls(build(local_only=True))
        except OSError:
            if not allow_download:
                raise
            return cls(build(local_only=False))

    @property
    def max_tokens(self) -> int:
        return int(self._model.max_seq_length)

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        """Return one unit-length float32 vector per text, in the same order."""
        if isinstance(texts, str) or not texts:
            raise ValueError("texts must be a non-empty list of strings.")
        for position, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Text at position {position} is empty or not a string.")

        token_ids = self._model.tokenizer(
            list(texts), add_special_tokens=True, truncation=False, padding=False
        )["input_ids"]
        for position, ids in enumerate(token_ids):
            if len(ids) > self.max_tokens:
                raise ValueError(
                    f"Text at position {position} has {len(ids)} tokens; the model limit is "
                    f"{self.max_tokens}. Split it into smaller chunks first."
                )

        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text, such as a user's question."""
        return self.encode([text])[0]
