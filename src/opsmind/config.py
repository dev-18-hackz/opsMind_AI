"""All OpsMind settings in one place.

Values come from, in order of priority: environment variables starting with
``OPSMIND_``, then a ``.env`` file in the current folder, then the defaults
below. Relative paths are relative to the folder the program is started from.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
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
    answer_backend: Literal["ollama", "openai_compatible"] = Field(
        default="ollama",
        description="Who writes answers: a local Ollama model, or a hosted OpenAI-compatible API.",
    )
    llm_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        description="Address of the OpenAI-compatible API (Groq by default).",
    )
    llm_model: str = Field(
        default="qwen/qwen3.8-27b", min_length=1, description="Hosted model that writes answers."
    )
    llm_api_key: SecretStr | None = Field(
        default=None,
        # OPSMIND_GROQ_API_KEY is accepted too, as first suggested in the docs.
        validation_alias=AliasChoices("OPSMIND_LLM_API_KEY", "OPSMIND_GROQ_API_KEY"),
        description="Key for the hosted API; put it in .env only (never commit it).",
    )
    llm_reasoning_effort: str | None = Field(
        default="none",
        description=(
            "Sent as reasoning_effort when set. 'none' turns thinking off for Qwen 3 on Groq; "
            "gpt-oss models need 'low', 'medium' or 'high'. Empty sends nothing."
        ),
    )
    outside_allowed_classifications: list[str] = Field(
        default=["public", "synthetic"],
        description=(
            "Document classifications whose passages may be sent to a model outside this "
            "machine (hosted API or remote Ollama). Add internal or private only with approval; "
            "unclassified documents are never sent."
        ),
    )
    llm_timeout_seconds: float = Field(
        default=60.0, gt=0, description="How long to wait for the hosted API before giving up."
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
    show_check_warnings: bool = Field(
        default=False,
        description=(
            "Show the sentence check's warnings (not confirmed / contradicts) in ask and chat. "
            "Off since 2026-12-21: measured against hand labels, most of its warnings were "
            "false alarms. The check still runs and every eval still records its verdicts."
        ),
    )
    answer_cache: bool = Field(
        default=True, description="Reuse saved answers to questions asked before."
    )
    answer_cache_path: Path = Field(
        default=Path("data/cache/answers.sqlite3"), description="File holding saved answers."
    )

    @field_validator("outside_allowed_classifications")
    @classmethod
    def _known_classifications(cls, value: list[str]) -> list[str]:
        from opsmind.security import allowed_classifications

        return sorted(allowed_classifications(value))


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them for the rest of the program."""
    return Settings()
