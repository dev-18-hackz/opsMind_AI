import dataclasses
from pathlib import Path

import pytest

from opsmind import cli
from opsmind.config import Settings, get_settings
from opsmind.generation.answer import AnswerStatus
from opsmind.generation.verification import SentenceCheck, Verdict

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
    output = capsys.readouterr().out
    assert "Indexed 34 sections from 5 document(s)" in output
    assert "Left out superseded version(s): NEX-FIN-TRAVEL-001 v1.0." in output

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
    assert output.count("Indexed 34 sections") == 2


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


# ---- ask/chat output, with fakes instead of models ----


class FakeAnswerService:
    def __init__(self, *, from_cache=False):
        self.questions = []
        self.from_cache = from_cache
        self.events = []

    def answer(self, question, *, on_text=None, on_evidence=None):
        from opsmind.generation.answer import Answer, AnswerStatus, LabelledSource
        from opsmind.generation.base import Generation
        from opsmind.models import Chunk, SearchHit

        self.questions.append(question)
        if question == "break":
            raise ValueError("The question must not be empty.")
        chunk = Chunk("D:1:0", "D", "1", "2. Entitlement", 0, 0, 10, "Twenty days.")
        source = LabelledSource("S1", SearchHit(chunk, 0.8, 1))
        if on_evidence is not None:
            self.events.append("evidence")
            on_evidence((source,), 0.04)
        if on_text is not None:
            self.events.append("text")
            on_text("Twenty days ")
            on_text("[S1].")
        generation = Generation("Twenty days [S1].", "fake-model", 300, 5, 2.0, False)
        return Answer(
            question,
            "Twenty days [S1].",
            AnswerStatus.ANSWERED,
            (source,),
            ("S1",),
            (),
            generation,
            evidence=(source,),
            search_seconds=0.04,
            from_cache=self.from_cache,
        )


class FakeGenerator:
    def __init__(self):
        self.preloaded = False
        self.closed = False

    def preload(self):
        self.preloaded = True

    def close(self):
        self.closed = True


@pytest.fixture
def fake_service(monkeypatch):
    service, generator = FakeAnswerService(), FakeGenerator()
    calls = []

    def load(settings, top_k, *, use_cache=True):
        calls.append(use_cache)
        return service, generator

    monkeypatch.setattr(cli, "load_answer_service", load)
    generator.cache_calls = calls
    return service, generator


def test_answer_is_printed_as_it_is_written_with_timing_and_sources(capsys):
    cli.ask_and_print(FakeAnswerService(), "How many days?")
    output = capsys.readouterr().out
    assert "Twenty days [S1]." in output
    assert "Status: answered" in output
    assert "first words after" in output
    assert "reading 300 tokens" in output
    assert "[S1, cited]" in output


def test_passages_are_shown_before_the_answer(capsys):
    service = FakeAnswerService()
    cli.ask_and_print(service, "How many days?")
    output = capsys.readouterr().out
    assert service.events == ["evidence", "text"]
    assert output.index("Policy text (found in 0.04 s):") < output.index("Answer:")
    assert output.index("Twenty days.") < output.index("Answer:")
    assert "passages after 0.04 s" in output
    assert "[S1, cited] score 0.800 | D v1 | 2. Entitlement (shown above)" in output


def test_reused_answer_says_so(capsys):
    cli.ask_and_print(FakeAnswerService(from_cache=True), "How many days?")
    output = capsys.readouterr().out
    assert "answer reused from an earlier identical question (it first took 2.0 s" in output


def test_cache_info_and_clear(monkeypatch, tmp_path, capsys):
    from opsmind.generation.base import Generation, Message
    from opsmind.generation.cache import AnswerCache

    path = tmp_path / "answers.sqlite3"
    monkeypatch.setenv("OPSMIND_ANSWER_CACHE_PATH", str(path))
    get_settings.cache_clear()
    try:
        AnswerCache(path, namespace="m").put(
            "q", [Message("user", "q")], Generation("a", "m", 1, 1, 1.0, False)
        )
        assert cli.main(["cache", "info"]) == 0
        assert "1 saved answer(s)" in capsys.readouterr().out
        assert cli.main(["cache", "clear"]) == 0
        assert "Deleted 1 saved answer(s)" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()


def test_chat_answers_until_an_empty_line(fake_service, capsys):
    service, generator = fake_service
    replies = iter(["How many days?", "And for part-time staff?", ""])
    assert cli.run_chat(get_settings(), 3, read_line=lambda prompt: next(replies)) == 0
    assert service.questions == ["How many days?", "And for part-time staff?"]
    assert generator.preloaded and generator.closed


def test_chat_keeps_going_after_a_failed_question(fake_service, capsys):
    service, _ = fake_service
    replies = iter(["break", "How many days?", "exit"])
    cli.run_chat(get_settings(), 3, read_line=lambda prompt: next(replies))
    assert service.questions == ["break", "How many days?"]
    assert "Error: The question must not be empty." in capsys.readouterr().err


def test_eval_scores_questions_and_saves_a_report(fake_service, tmp_path, capsys):
    import json

    questions = tmp_path / "questions.jsonl"
    record = {
        "id": "days",
        "question": "How many days?",
        "answerable": True,
        "split": "development",
        "expected_sections": ["2. Entitlement"],
        "required_facts": [{"name": "20 days", "all_of": ["twenty days"]}],
    }
    questions.write_text(json.dumps(record) + "\n", encoding="utf-8")
    _, generator = fake_service
    generator.decoding_settings = lambda max_tokens: {"num_predict": max_tokens}

    exit_code = cli.run_eval(get_settings(), questions, None, 3, None, out_root=tmp_path / "out")

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "[1/1] PASS days answered | facts 1/1" in output
    assert "Passed                1/1" in output
    assert "Required facts        1/1" in output
    assert "passages shown first: 1/1" in output
    assert generator.cache_calls == [False]  # the evaluation never reuses saved answers
    reports = list((tmp_path / "out").iterdir())
    assert len(reports) == 1 and (reports[0] / "summary.json").exists()


def test_the_hosted_backend_is_chosen_from_settings_and_refuses_private_documents(tmp_path):
    from opsmind.config import Settings
    from opsmind.generation.base import GenerationError
    from opsmind.generation.ollama import OllamaGenerator
    from opsmind.generation.openai_compatible import OpenAICompatibleGenerator
    from opsmind.security import PayloadGuard

    assert isinstance(cli.make_generator(Settings(_env_file=None)), OllamaGenerator)
    hosted = Settings(
        _env_file=None,
        answer_backend="openai_compatible",
        OPSMIND_LLM_API_KEY="k",
        documents_dir=tmp_path / "sample",
    )
    with pytest.raises(GenerationError, match="payload guard"):
        cli.make_generator(hosted)  # never without the guard built from the index
    generator = cli.make_generator(hosted, PayloadGuard.unchecked("constructor test"))
    assert isinstance(generator, OpenAICompatibleGenerator)
    assert generator.decoding_settings(100)["reasoning_effort"] == "none"
    assert cli.answer_model_name(hosted) == "qwen/qwen3.8-27b @ api.groq.com"
    private = hosted.model_copy(update={"documents_dir": tmp_path / "data" / "private"})
    with pytest.raises(GenerationError, match="Refusing to send passages"):
        cli.make_generator(private, PayloadGuard.unchecked("constructor test"))


class ContradictedAnswerService(FakeAnswerService):
    """The sentence check called the answer's sentence a contradiction."""

    def answer(self, question, *, on_text=None, on_evidence=None):
        plain = super().answer(question, on_text=on_text, on_evidence=on_evidence)
        return dataclasses.replace(
            plain,
            status=AnswerStatus.CONTRADICTED,
            unsupported_sentences=("Twenty days.",),
            checks=(SentenceCheck("Twenty days.", Verdict.CONTRADICTED, "S1", 0.01, 0.97),),
        )


def test_check_warnings_are_hidden_by_default(capsys):
    cli.ask_and_print(ContradictedAnswerService(), "How many days?")
    output = capsys.readouterr().out
    assert "Contradicts the policy text" not in output
    assert "WARNING:" not in output
    assert "confirmed by a passage" not in output  # the check's claim is not made either
    assert "Status: answered (compare it with the policy text shown" in output


def test_check_warnings_are_shown_when_switched_on(capsys):
    cli.ask_and_print(ContradictedAnswerService(), "How many days?", show_check_warnings=True)
    output = capsys.readouterr().out
    assert "!! Contradicts the policy text: Twenty days." in output
    assert "Status: contradicted (WARNING: a sentence contradicts the policy text" in output


def test_statuses_that_do_not_come_from_the_check_are_always_shown(capsys):
    class Refusal(FakeAnswerService):
        def answer(self, question, *, on_text=None, on_evidence=None):
            plain = super().answer(question, on_text=on_text, on_evidence=on_evidence)
            return dataclasses.replace(plain, status=AnswerStatus.CUT_OFF)

    cli.ask_and_print(Refusal(), "How many days?")
    assert "Status: cut_off (WARNING: the answer hit the length limit" in capsys.readouterr().out


def test_the_setting_defaults_to_off(monkeypatch):
    monkeypatch.delenv("OPSMIND_SHOW_CHECK_WARNINGS", raising=False)
    assert Settings(_env_file=None).show_check_warnings is False
