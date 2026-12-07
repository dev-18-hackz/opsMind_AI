import pytest

from opsmind.generation.base import Generation, Message
from opsmind.generation.cache import AnswerCache, cache_key, normalise_question

MESSAGES = [Message("system", "Answer from the passages."), Message("user", "how many days")]


def generation(text="Twenty days.", *, hit_token_limit=False) -> Generation:
    return Generation(text, "qwen", 300, 5, 2.5, hit_token_limit, {"temperature": 0.0})


@pytest.mark.parametrize(
    "question",
    ["How many days?", "  how   many DAYS ", "how many days.", "How many days ?!"],
)
def test_case_spacing_and_final_punctuation_are_ignored(question):
    assert normalise_question(question) == "how many days"


def test_other_punctuation_still_matters():
    assert normalise_question("Isn't it 5?") != normalise_question("Is it 5?")


def test_saved_answer_is_returned_unchanged(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", namespace="qwen")
    assert cache.get(MESSAGES) is None
    assert cache.put("How many days?", MESSAGES, generation())
    assert cache.get(MESSAGES) == generation()
    assert cache.count() == 1


def test_different_model_settings_do_not_match(tmp_path):
    path = tmp_path / "a.sqlite3"
    AnswerCache(path, namespace="qwen 3b").put("q", MESSAGES, generation())
    assert AnswerCache(path, namespace="qwen 1.5b").get(MESSAGES) is None


def test_different_passages_do_not_match(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", namespace="qwen")
    cache.put("q", MESSAGES, generation())
    changed = [MESSAGES[0], Message("user", "how many days (policy v2)")]
    assert cache.get(changed) is None
    assert cache_key("qwen", MESSAGES) != cache_key("qwen", changed)


def test_answer_cut_off_at_the_limit_is_not_saved(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", namespace="qwen")
    assert not cache.put("q", MESSAGES, generation(hit_token_limit=True))
    assert cache.get(MESSAGES) is None


def test_saving_again_replaces_the_old_answer(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", namespace="qwen")
    cache.put("q", MESSAGES, generation("Old."))
    cache.put("q", MESSAGES, generation("New."))
    assert cache.get(MESSAGES).text == "New."
    assert cache.count() == 1


def test_clear_deletes_everything(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", namespace="qwen")
    assert cache.clear() == 0  # no file yet
    cache.put("q", MESSAGES, generation())
    assert cache.clear() == 1
    assert cache.get(MESSAGES) is None


def test_unreadable_file_behaves_as_an_empty_cache(tmp_path):
    path = tmp_path / "a.sqlite3"
    path.write_bytes(b"this is not a database" * 100)
    cache = AnswerCache(path, namespace="qwen")
    assert cache.get(MESSAGES) is None
    assert not cache.put("q", MESSAGES, generation())
    assert cache.last_error


def test_folder_is_created(tmp_path):
    cache = AnswerCache(tmp_path / "new" / "folder" / "a.sqlite3", namespace="qwen")
    assert cache.put("q", MESSAGES, generation())
