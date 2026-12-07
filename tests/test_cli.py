from pathlib import Path

import pytest

from opsmind import cli
from opsmind.config import get_settings

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture
def isolated_settings(monkeypatch, tmp_path):
    """Point the CLI at the sample documents and a temporary index folder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPSMIND_DOCUMENTS_DIR", str(SAMPLE_DIR))
    monkeypatch.setenv("OPSMIND_INDEX_DIR", str(tmp_path / "index"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main([])
    assert exit_info.value.code == 2
    assert "required" in capsys.readouterr().err


def test_search_needs_a_question(capsys):
    with pytest.raises(SystemExit):
        cli.main(["search"])
    assert "question" in capsys.readouterr().err


@pytest.mark.integration
def test_search_before_indexing_explains_what_to_do(isolated_settings, capsys):
    assert cli.main(["search", "anything"]) == 1
    assert "opsmind index" in capsys.readouterr().err


@pytest.mark.integration
def test_index_then_search(isolated_settings, capsys):
    assert cli.main(["index"]) == 0
    assert "Indexed 6 sections from 1 document(s)" in capsys.readouterr().out

    assert cli.main(["search", "When do carried-forward days expire?", "--top-k", "2"]) == 0
    output = capsys.readouterr().out
    assert "[1] score" in output
    assert "4. Carry-forward" in output.split("[2]")[0]


@pytest.mark.integration
def test_indexing_twice_rebuilds_instead_of_duplicating(isolated_settings, capsys):
    assert cli.main(["index"]) == 0
    assert cli.main(["index"]) == 0
    output = capsys.readouterr().out
    assert "Removed the previous index" in output
    assert output.count("Indexed 6 sections") == 2


def test_ask_needs_a_question(capsys):
    with pytest.raises(SystemExit):
        cli.main(["ask"])
    assert "question" in capsys.readouterr().err


@pytest.mark.ollama
def test_index_then_ask(isolated_settings, capsys):
    assert cli.main(["index"]) == 0
    capsys.readouterr()

    assert cli.main(["ask", "How many annual leave days do employees receive?"]) == 0
    output = capsys.readouterr().out
    assert "Answer:" in output
    assert "Status: " in output
    assert "[S1, " in output
