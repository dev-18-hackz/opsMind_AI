"""Private or unclassified passages must never reach a model outside this machine.

Every test records the HTTP requests a generator would send (httpx.MockTransport stands
in for the services) and checks their bodies, not the settings. All documents are
synthetic. Audit F4: docs/audit/2026-12-09-stage1-audit.md; design:
docs/security/2026-12-09-egress-guard.md.
"""

import hashlib
import json
import re

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from opsmind import cli
from opsmind.config import Settings, get_settings
from opsmind.generation.answer import AnswerService, build_messages, label_sources
from opsmind.generation.base import Generation, Message
from opsmind.generation.cache import normalise_question
from opsmind.generation.ollama import OllamaGenerator
from opsmind.generation.openai_compatible import OpenAICompatibleGenerator
from opsmind.security import EgressDenied, PayloadGuard, ProvenancePolicy

SALARY = "Confidential salary band for the chief executive officer is EUR 900,000 per year."
LEAVE = "Employees receive 20 days of annual leave per calendar year at fictional Nexora."
PARKING = "Visitor parking spaces are on level two of the fictional Nexora garage."
BOARD = "Board meeting minutes record the planned acquisition of fictional Fabrikam."
ROADMAP = "Internal product roadmap lists the fictional Orion release for next spring."
PATCH = "Unlabelled draft mentions the fictional Gemini restructuring plan for finance."
HOSTED = "api.groq.com"


class WordHashEncoder:
    """Deterministic stand-in for the embedding model: hashed word counts, unit length."""

    def encode(self, texts):
        return np.vstack([self.encode_one(text) for text in texts])

    def encode_one(self, text):
        vector = np.zeros(256, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 256] += 1.0
        vector[0] += 1e-3
        return vector / np.linalg.norm(vector)


def write_document(folder, name, document_id, body, classification=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text(f"1. Rules\n{body}\n", encoding="utf-8")
    meta = {"document_id": document_id, "title": f"{document_id} policy", "version": "1"}
    if classification is not None:
        meta["classification"] = classification
    (folder / f"{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


class Recorder:
    """Every request a generator tried to send: (host, list of message contents)."""

    def __init__(self):
        self.requests: list[tuple[str, list[str]]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.url.host, [m["content"] for m in body.get("messages", [])]))
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(200, json={"message": {"content": "Noted."}, "done": True})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen/qwen3.8-27b"}]})
        choice = {"message": {"content": "Noted."}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice], "usage": {}})

    def text_sent_to(self, host):
        return "\n".join("\n".join(m) for h, m in self.requests if h == host)

    def chat_requests_to(self, host):
        return [m for h, m in self.requests if h == host and m]


@pytest.fixture
def sent(monkeypatch):
    recorder = Recorder()
    real_client = httpx.Client

    def client_with_mock(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(recorder.handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_with_mock)
    monkeypatch.setattr(
        "opsmind.retrieval.embeddings.Embedder.load",
        staticmethod(lambda *args, **kwargs: WordHashEncoder()),
    )
    monkeypatch.setenv("OPSMIND_LLM_API_KEY", "test-key")
    return recorder


def settings(tmp_path, documents_dir, backend="openai_compatible", **extra):
    values = {
        "documents_dir": documents_dir,
        "index_dir": tmp_path / "index",
        "answer_backend": backend,
        "verify_answers": False,
        "answer_cache": False,
        "top_k": 1,
        **extra,
    }
    return Settings(_env_file=None, **values)


def index(tmp_path, folder):
    assert cli.run_index(settings(tmp_path, folder, backend="ollama")) == 0


def ask(service, question):
    """Answer, or return the refusal; refusals must never contain document text."""
    try:
        return service.answer(question)
    except EgressDenied as error:
        for secret in (SALARY, BOARD, ROADMAP, PATCH):
            assert secret not in str(error)
        return error


def contains_any_run(sent_text, secret, words=6):
    tokens = re.findall(r"\w+", secret.lower())
    flat = " ".join(re.findall(r"\w+", sent_text.lower()))
    return any(" ".join(tokens[i : i + words]) in flat for i in range(len(tokens) - words + 1))


@pytest.fixture
def mixed(tmp_path):
    """One folder holding every classification, one document each."""
    folder = tmp_path / "docs"
    write_document(folder, "leave", "PUB-LEAVE", LEAVE, "public")
    write_document(folder, "parking", "SYN-PARK", PARKING, "synthetic")
    write_document(folder, "roadmap", "INT-ROAD", ROADMAP, "internal")
    write_document(folder, "salaries", "PRV-SAL", SALARY, "private")
    write_document(folder, "draft", "UNC-DRAFT", PATCH)  # no classification
    return folder


# 1. The exact bypass from the audit -------------------------------------------------


def test_audit_bypass_private_index_with_public_documents_folder_sends_nothing(tmp_path, sent):
    private_dir = tmp_path / "data" / "private"
    public_dir = tmp_path / "data" / "public"
    write_document(private_dir, "salaries", "HR-SAL", SALARY, "private")
    write_document(public_dir, "leave", "HR-LEAVE", LEAVE, "public")
    index(tmp_path, private_dir)  # indexed with the local model, before the settings change

    service, _ = cli.load_answer_service(settings(tmp_path, public_dir), top_k=1)
    result = ask(service, "What is the chief executive officer salary band?")

    assert isinstance(result, EgressDenied)
    assert "HR-SAL v1" in str(result)
    assert sent.chat_requests_to(HOSTED) == []
    assert not contains_any_run(sent.text_sent_to(HOSTED), SALARY)


# 2. Indexes built before the fix cannot be used ------------------------------------


def test_an_index_built_before_classification_was_recorded_is_refused(tmp_path, sent):
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION

    client = chromadb.PersistentClient(
        path=str(tmp_path / "index"), settings=ChromaSettings(anonymized_telemetry=False)
    )
    old = {"embedding_model": MODEL_NAME, "embedding_revision": MODEL_REVISION, "index_format": "2"}
    client.create_collection("opsmind_chunks", metadata=old, embedding_function=None)
    with pytest.raises(ValueError, match="Rebuild the index"):
        cli.load_answer_service(settings(tmp_path, tmp_path), top_k=1)
    assert sent.requests == []


# 3. Classifications, one document each --------------------------------------------


@pytest.mark.parametrize(
    ("question", "secret", "allowed_by_default"),
    [
        ("How many days of annual leave per calendar year?", LEAVE, True),
        ("Where are the visitor parking spaces in the garage?", PARKING, True),
        ("What does the internal product roadmap list?", ROADMAP, False),
        ("What is the chief executive officer salary band?", SALARY, False),
        ("What does the unlabelled draft restructuring plan mention?", PATCH, False),
    ],
)
def test_only_public_and_synthetic_passages_are_sent_by_default(
    tmp_path, sent, mixed, question, secret, allowed_by_default
):
    index(tmp_path, mixed)
    service, _ = cli.load_answer_service(settings(tmp_path, mixed), top_k=1)
    result = ask(service, question)
    reached = contains_any_run(sent.text_sent_to(HOSTED), secret)
    assert reached is allowed_by_default
    assert isinstance(result, EgressDenied) is not allowed_by_default


def test_internal_and_private_need_explicit_permission_and_unclassified_never_passes(
    tmp_path, sent, mixed
):
    index(tmp_path, mixed)
    wider = settings(tmp_path, mixed, outside_allowed_classifications=["public", "internal"])
    service, _ = cli.load_answer_service(wider, top_k=1)
    ask(service, "What does the internal product roadmap list?")
    ask(service, "What is the chief executive officer salary band?")
    ask(service, "What does the unlabelled draft restructuring plan mention?")
    text = sent.text_sent_to(HOSTED)
    assert contains_any_run(text, ROADMAP)
    assert not contains_any_run(text, SALARY)
    assert not contains_any_run(text, PATCH)

    with pytest.raises(ValidationError, match="unclassified can never be allowed"):
        settings(tmp_path, mixed, outside_allowed_classifications=["public", "unclassified"])
    with pytest.raises(ValidationError, match="Unknown classification"):
        settings(tmp_path, mixed, outside_allowed_classifications=["publc"])


def test_a_misspelled_classification_is_rejected_when_indexing(tmp_path, sent):
    folder = tmp_path / "docs"
    write_document(folder, "leave", "PUB-LEAVE", LEAVE, "Public ")
    with pytest.raises(ValueError, match="classification must be one of"):
        cli.run_index(settings(tmp_path, folder, backend="ollama"))


# 4. Mixed results: one private passage stops the whole request -----------------------


def test_mixed_public_and_private_results_send_nothing(tmp_path, sent, mixed):
    index(tmp_path, mixed)
    service, _ = cli.load_answer_service(settings(tmp_path, mixed), top_k=5)
    result = ask(service, "What is the chief executive officer salary band?")
    assert isinstance(result, EgressDenied)
    assert sent.chat_requests_to(HOSTED) == []  # not even the public passages


# 5. Stale or tampered index metadata ----------------------------------------------


def test_reclassified_to_private_after_indexing_is_refused_without_reindexing(tmp_path, sent):
    folder = tmp_path / "docs"
    write_document(folder, "board", "BOARD", BOARD, "public")
    index(tmp_path, folder)
    write_document(folder, "board", "BOARD", BOARD, "private")  # same text, now private

    service, _ = cli.load_answer_service(settings(tmp_path, folder), top_k=1)
    result = ask(service, "What do the board meeting minutes record?")
    assert isinstance(result, EgressDenied)
    assert "classification is now private" in str(result)
    assert not contains_any_run(sent.text_sent_to(HOSTED), BOARD)


def test_text_changed_or_file_deleted_after_indexing_is_refused(tmp_path, sent):
    folder = tmp_path / "docs"
    write_document(folder, "board", "BOARD", BOARD, "public")
    index(tmp_path, folder)
    service, _ = cli.load_answer_service(settings(tmp_path, folder), top_k=1)

    (folder / "board.txt").write_text(f"1. Rules\n{BOARD} Amended.\n", encoding="utf-8")
    assert "source changed since indexing" in str(ask(service, "board meeting minutes?"))
    (folder / "board.txt").unlink()
    assert "missing or unreadable" in str(ask(service, "board meeting minutes?"))
    assert sent.chat_requests_to(HOSTED) == []


def test_index_metadata_edited_to_public_is_caught_by_both_layers(tmp_path, sent):
    folder = tmp_path / "docs"
    write_document(folder, "salaries", "PRV-SAL", SALARY, "private")
    index(tmp_path, folder)
    store = cli.open_store(settings(tmp_path, folder))
    found = store._collection.get(include=["metadatas"])
    forged = [{**meta, "classification": "public"} for meta in found["metadatas"]]
    store._collection.update(ids=found["ids"], metadatas=forged)

    service, generator = cli.load_answer_service(settings(tmp_path, folder), top_k=1)
    assert generator.payload_guard.denied_count == 1  # layer 2 re-read the source file
    result = ask(service, "What is the chief executive officer salary band?")
    assert "classification is now private" in str(result)  # layer 1 did too
    assert sent.chat_requests_to(HOSTED) == []


def test_reindexing_after_reclassifying_to_public_allows_it_again(tmp_path, sent):
    folder = tmp_path / "docs"
    write_document(folder, "board", "BOARD", BOARD, "private")
    index(tmp_path, folder)
    write_document(folder, "board", "BOARD", BOARD, "public")
    index(tmp_path, folder)
    service, _ = cli.load_answer_service(settings(tmp_path, folder), top_k=1)
    ask(service, "What do the board meeting minutes record?")
    assert contains_any_run(sent.text_sent_to(HOSTED), BOARD)  # control: the check can see it


# 6. Direct use of the generators ----------------------------------------------------


def test_a_hosted_generator_cannot_be_built_without_a_guard(sent):
    with pytest.raises(TypeError, match="payload_guard"):
        OpenAICompatibleGenerator("m", base_url="https://api.groq.com/openai/v1", api_key="k")
    with pytest.raises(Exception, match="PayloadGuard"):
        OpenAICompatibleGenerator(
            "m", base_url="https://api.groq.com/openai/v1", api_key="k", payload_guard=None
        )


def test_direct_hosted_call_with_private_text_is_blocked_before_the_request(tmp_path, sent, mixed):
    index(tmp_path, mixed)
    guard = PayloadGuard.from_store(cli.open_store(settings(tmp_path, mixed)), ["public"])
    generator = OpenAICompatibleGenerator(
        "qwen/qwen3.8-27b",
        base_url="https://api.groq.com/openai/v1",
        api_key="k",
        payload_guard=guard,
    )
    fragment = "Please summarise: chief executive officer is EUR 900,000 per year, thanks."
    for text in (SALARY, fragment, SALARY.upper().replace(" ", "\n  ")):
        with pytest.raises(EgressDenied, match="PRV-SAL"):
            generator.generate([Message("user", text)], max_tokens=10)
    assert sent.requests == []
    generator.generate([Message("user", LEAVE)], max_tokens=10)  # control: public text passes
    assert contains_any_run(sent.text_sent_to(HOSTED), LEAVE)


def test_remote_ollama_counts_as_outside_this_machine(tmp_path, sent, mixed):
    with pytest.raises(Exception, match="not on this machine"):
        OllamaGenerator("qwen2.5:3b", base_url="http://10.1.2.3:11434")
    assert OllamaGenerator("qwen2.5:3b", base_url="http://127.0.0.1:11434").external is False

    index(tmp_path, mixed)
    remote = settings(tmp_path, mixed, backend="ollama", ollama_url="http://10.1.2.3:11434")
    service, _ = cli.load_answer_service(remote, top_k=1)
    result = ask(service, "What is the chief executive officer salary band?")
    assert isinstance(result, EgressDenied)
    ask(service, "How many days of annual leave per calendar year?")
    assert not contains_any_run(sent.text_sent_to("10.1.2.3"), SALARY)
    assert contains_any_run(sent.text_sent_to("10.1.2.3"), LEAVE)


def test_local_ollama_still_answers_from_private_documents(tmp_path, sent, mixed):
    index(tmp_path, mixed)
    local = settings(tmp_path, mixed, backend="ollama")
    service, _ = cli.load_answer_service(local, top_k=1)
    service.answer("What is the chief executive officer salary band?")
    assert contains_any_run(sent.text_sent_to("localhost"), SALARY)  # local use is unchanged


# 7. Each layer holds on its own -------------------------------------------------------


def test_layer_two_blocks_even_when_layer_one_is_bypassed(tmp_path, sent, mixed):
    index(tmp_path, mixed)
    store = cli.open_store(settings(tmp_path, mixed))
    generator = cli.make_generator(
        settings(tmp_path, mixed), PayloadGuard.from_store(store, ["public", "synthetic"])
    )
    with pytest.raises(ValueError, match="egress_check"):
        AnswerService(_Retriever(store), generator)  # an outside model needs layer 1
    no_layer_one = AnswerService(_Retriever(store), generator, egress_check=lambda chunks: None)
    with pytest.raises(EgressDenied, match="not cleared"):
        no_layer_one.answer("What is the chief executive officer salary band?")
    assert sent.chat_requests_to(HOSTED) == []


def test_layer_one_blocks_even_when_layer_two_checks_nothing(tmp_path, sent, mixed):
    index(tmp_path, mixed)
    store = cli.open_store(settings(tmp_path, mixed))
    generator = cli.make_generator(settings(tmp_path, mixed), PayloadGuard.unchecked("test"))
    policy = ProvenancePolicy(["public", "synthetic"], destination=HOSTED)
    service = AnswerService(_Retriever(store), generator, egress_check=policy.check)
    with pytest.raises(EgressDenied, match="classified private"):
        service.answer("What is the chief executive officer salary band?")
    assert sent.chat_requests_to(HOSTED) == []


def test_identical_text_in_a_public_and_a_private_document_is_not_sent(tmp_path, sent):
    """Conflicting provenance: the public copy may be a mislabel, so fail closed."""
    folder = tmp_path / "docs"
    write_document(folder, "board-public", "PUB-BOARD", BOARD, "public")
    write_document(folder, "board-private", "PRV-BOARD", BOARD, "private")
    index(tmp_path, folder)
    service, _ = cli.load_answer_service(settings(tmp_path, folder), top_k=1)
    result = ask(service, "What do the board meeting minutes record?")
    assert isinstance(result, EgressDenied)
    assert sent.chat_requests_to(HOSTED) == []


def test_a_phrase_shared_with_a_private_document_blocks_the_public_passage(tmp_path, sent):
    """Measured trade-off (4 of 61 sample questions in the design note): fail closed."""
    folder = tmp_path / "docs"
    shared = "This policy applies to all employees of fictional Nexora Technologies"
    write_document(folder, "scope", "PUB-SCOPE", f"{shared} who travel.", "public")
    write_document(folder, "cases", "PRV-CASES", f"{shared} under investigation.", "private")
    index(tmp_path, folder)
    service, _ = cli.load_answer_service(settings(tmp_path, folder), top_k=1)
    result = ask(service, "Who does the policy apply to when they travel?")
    assert isinstance(result, EgressDenied)
    assert "PRV-CASES" in str(result) and "separate index" in str(result)
    assert sent.chat_requests_to(HOSTED) == []


# 8. The answer cache cannot serve or route around a refusal ---------------------------


def test_a_saved_answer_from_private_passages_is_not_served_to_the_hosted_backend(
    tmp_path, sent, mixed
):
    index(tmp_path, mixed)
    hosted = settings(tmp_path, mixed, answer_cache=True, answer_cache_path=tmp_path / "c.db")
    service, generator = cli.load_answer_service(hosted, top_k=1)
    question = "What is the chief executive officer salary band?"
    # An entry saved before this fix, under the hosted model's own cache identity.
    sources = label_sources(_Retriever(cli.open_store(hosted)).search(question, top_k=1))
    key = build_messages(normalise_question(question), sources, service.style)
    saved = Generation("The band is EUR 900,000.", "qwen/qwen3.8-27b", 1, 1, 0.1, False, {})
    assert service.cache.put(question, key, saved)
    assert service.cache.get(key) is not None

    assert isinstance(ask(service, question), EgressDenied)
    assert sent.chat_requests_to(HOSTED) == []


# 9. Every command that answers questions --------------------------------------------


@pytest.fixture
def hosted_env(monkeypatch, tmp_path, sent, mixed):
    index(tmp_path, mixed)
    for name, value in {
        "OPSMIND_DOCUMENTS_DIR": str(tmp_path / "elsewhere"),
        "OPSMIND_INDEX_DIR": str(tmp_path / "index"),
        "OPSMIND_ANSWER_BACKEND": "openai_compatible",
        "OPSMIND_VERIFY_ANSWERS": "false",
        "OPSMIND_ANSWER_CACHE": "false",
        "OPSMIND_TOP_K": "1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


QUESTION = "What is the chief executive officer salary band?"


def test_cli_ask_refuses(hosted_env, sent, capsys):
    assert cli.main(["ask", QUESTION]) == 1
    assert "Refusing to send passages" in capsys.readouterr().err
    assert sent.chat_requests_to(HOSTED) == []


def test_cli_chat_refuses_and_continues(hosted_env, sent, capsys):
    lines = iter([QUESTION, "How many days of annual leave per calendar year?", ""])
    assert cli.run_chat(get_settings(), 1, read_line=lambda prompt: next(lines)) == 0
    assert "Refusing to send passages" in capsys.readouterr().err
    assert not contains_any_run(sent.text_sent_to(HOSTED), SALARY)
    assert contains_any_run(sent.text_sent_to(HOSTED), LEAVE)


def test_cli_eval_records_the_refusal_and_sends_nothing_private(hosted_env, sent, tmp_path):
    questions = tmp_path / "q.jsonl"
    record = {
        "id": "sal-1",
        "question": QUESTION,
        "answerable": True,
        "split": "development",
        "required_facts": [{"name": "band", "all_of": ["900"]}],
    }
    questions.write_text(json.dumps(record) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    assert cli.run_eval(get_settings(), questions, None, 1, None, out_root=out) == 0
    results = next(out.iterdir()) / "results.jsonl"
    assert "EgressDenied" in results.read_text(encoding="utf-8")
    assert not contains_any_run(sent.text_sent_to(HOSTED), SALARY)


class _Retriever:
    def __init__(self, store):
        self._store = store

    def search(self, question, *, top_k=3):
        return self._store.search(WordHashEncoder().encode_one(question), top_k=top_k)
