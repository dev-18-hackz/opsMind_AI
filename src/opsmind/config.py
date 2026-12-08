"""All OpsMind settings in one place.

Values come from, in order of priority: environment variables starting with
``OPSMIND_``, then a ``.env`` file in the current folder, then the defaults
below. Relative paths are relative to the folder the program is started from.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPSMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    documents_dir: Path = Field(
        default=Path("data/sample"), description="Folder of .txt documents with .meta.json files."
    )
    index_dir: Path = Field(
        default=Path("data/index"), description="Folder where ChromaDB saves the search index."
    )
    collection_name: str = Field(
        default="opsmind_chunks", min_length=3, description="ChromaDB collection name."
    )
    index_superseded: bool = Field(
        default=False,
        description="Also index documents marked superseded (normally only current versions).",
    )
    top_k: int = Field(default=3, ge=1, le=20, description="Number of chunks returned per search.")
    model_cache_dir: Path | None = Field(
        default=None,
        description="Where models are downloaded; empty means the Hugging Face default.",
    )
    ollama_url: str = Field(
        default="http://localhost:11434", description="Address of the Ollama app."
    )
    ollama_model: str = Field(
        default="qwen2.5:3b", min_length=1, description="Ollama model that writes answers."
    )
    ollama_context_tokens: int = Field(
        default=4096, ge=512, le=131072, description="Prompt plus answer size limit, in tokens."
    )
    ollama_timeout_seconds: float = Field(
        default=120.0, gt=0, description="How long to wait for Ollama before giving up."
    )
    ollama_keep_alive: str = Field(
        default="30m", description="How long Ollama keeps the model loaded after a question."
    )
    answer_style: Literal["opsmind_cites", "model_cites"] = Field(
        default="opsmind_cites",
        description="Who adds citations: OpsMind (checked, default) or the model itself.",
    )
    answer_max_tokens: int = Field(
        default=256, ge=16, le=2048, description="Longest answer the model may write, in tokens."
    )
    evidence_passages: int = Field(
        default=2, ge=0, le=20, description="Passages shown at once, before the model's answer."
    )
    evidence_min_score: float = Field(
        default=0.3,
        ge=-1.0,
        le=1.0,
        description="Passages scoring lower are not shown first (they are not about the question).",
    )
    verify_answers: bool = Field(
        default=True,
        description="Check each answer sentence against the passages with an NLI model.",
    )
    answer_cache: bool = Field(
        default=True, description="Reuse saved answers to questions asked before."
    )
    answer_cache_path: Path = Field(
        default=Path("data/cache/answers.sqlite3"), description="File holding saved answers."
    )


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them for the rest of the program."""
    return Settings()
