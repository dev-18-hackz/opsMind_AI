import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from opsmind.config import Settings


@pytest.fixture(autouse=True)
def isolate_from_real_settings(monkeypatch, tmp_path):
    """Run each test in an empty folder with no OPSMIND_ variables, so a real .env can't leak in."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("OPSMIND_"):
            monkeypatch.delenv(name)


def test_defaults():
    settings = Settings()
    assert settings.documents_dir == Path("data/sample")
    assert settings.index_dir == Path("data/index")
    assert settings.collection_name == "opsmind_chunks"
    assert settings.top_k == 3
    assert settings.model_cache_dir is None
    assert settings.ollama_url == "http://localhost:11434"
    assert settings.ollama_model == "qwen2.5:3b"
    assert settings.ollama_context_tokens == 4096
    assert settings.answer_max_tokens == 256
    assert settings.ollama_keep_alive == "30m"
    assert settings.answer_style == "opsmind_cites"


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("OPSMIND_TOP_K", "5")
    monkeypatch.setenv("OPSMIND_INDEX_DIR", "somewhere/else")
    settings = Settings()
    assert settings.top_k == 5
    assert settings.index_dir == Path("somewhere/else")


def test_dotenv_file_is_read(tmp_path):
    (tmp_path / ".env").write_text("OPSMIND_COLLECTION_NAME=policies_v2\n", encoding="utf-8")
    assert Settings().collection_name == "policies_v2"


def test_environment_variable_beats_dotenv_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("OPSMIND_TOP_K=4\n", encoding="utf-8")
    monkeypatch.setenv("OPSMIND_TOP_K", "6")
    assert Settings().top_k == 6


@pytest.mark.parametrize("value", ["0", "21", "three"])
def test_invalid_top_k_is_rejected(monkeypatch, value):
    monkeypatch.setenv("OPSMIND_TOP_K", value)
    with pytest.raises(ValidationError, match="top_k"):
        Settings()


def test_too_short_collection_name_is_rejected(monkeypatch):
    monkeypatch.setenv("OPSMIND_COLLECTION_NAME", "ab")
    with pytest.raises(ValidationError, match="collection_name"):
        Settings()


def test_model_can_be_switched_without_code_changes(monkeypatch):
    monkeypatch.setenv("OPSMIND_OLLAMA_MODEL", "qwen2.5:7b")
    assert Settings().ollama_model == "qwen2.5:7b"


@pytest.mark.parametrize("value", ["8", "5000"])
def test_answer_length_limit_is_checked(monkeypatch, value):
    monkeypatch.setenv("OPSMIND_ANSWER_MAX_TOKENS", value)
    with pytest.raises(ValidationError, match="answer_max_tokens"):
        Settings()


def test_answer_style_must_be_a_known_value(monkeypatch):
    monkeypatch.setenv("OPSMIND_ANSWER_STYLE", "model_cites")
    assert Settings().answer_style == "model_cites"
    monkeypatch.setenv("OPSMIND_ANSWER_STYLE", "both")
    with pytest.raises(ValidationError, match="answer_style"):
        Settings()


def test_hosted_model_key_is_secret_and_accepts_both_names(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPSMIND_GROQ_API_KEY", "gsk-test")
    settings = Settings()
    assert settings.llm_api_key.get_secret_value() == "gsk-test"
    assert "gsk-test" not in repr(settings)
    monkeypatch.setenv("OPSMIND_LLM_API_KEY", "other")
    assert Settings().llm_api_key.get_secret_value() == "other"
    assert Settings().answer_backend == "ollama"
