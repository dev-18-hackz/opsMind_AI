"""All OpsMind settings in one place.

Values come from, in order of priority: environment variables starting with
``OPSMIND_``, then a ``.env`` file in the current folder, then the defaults
below. Relative paths are relative to the folder the program is started from.
"""

from functools import lru_cache
from pathlib import Path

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
    top_k: int = Field(default=3, ge=1, le=20, description="Number of chunks returned per search.")
    model_cache_dir: Path | None = Field(
        default=None,
        description="Where models are downloaded; empty means the Hugging Face default.",
    )


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them for the rest of the program."""
    return Settings()
