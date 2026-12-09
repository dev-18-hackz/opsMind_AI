"""Evaluation runs record enough to be reproduced: code, benchmark, evaluator, index, prompt,
model, environment and, per question, the retrieved passages. All documents are synthetic."""

import hashlib
import json
import re
import shutil
import subprocess

import httpx
import numpy as np
import pytest

from opsmind import cli
from opsmind.config import Settings
from opsmind.evaluation import provenance
from opsmind.evaluation.dataset import load_questions
from opsmind.evaluation.runner import file_sha256
from opsmind.generation.base import Message
from opsmind.generation.ollama import OllamaGenerator
from opsmind.ingestion.chunking import chunk_by_section
from opsmind.ingestion.loader import load_directory

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git("init", "-q", cwd=root)
    git("config", "user.email", "test@example.com", cwd=root)
    git("config", "user.name", "Test", cwd=root)
    (root / ".gitignore").write_text("ignored/\n")
    (root / "code.py").write_text("x = 1\n")
    git("add", ".", cwd=root)
    git("commit", "-q", "-m", "first", cwd=root)
    return root


# --- Code ------------------------------------------------------------------------------


@needs_git
def test_a_clean_tree_records_the_full_commit_and_no_diff(repo):
    record, diff = provenance.git_state(repo)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert record == {
        "available": True,
        "commit": head,
        "dirty": False,
        "diff_sha256": None,
        "diff_file": None,
        "untracked": {},
    }
    assert diff == b""


@needs_git
def test_uncommitted_changes_are_captured_exactly(repo):
    (repo / "code.py").write_text("x = 2\n")
    (repo / "new.py").write_text("y = 3\n")
    (repo / "ignored").mkdir()
    (repo / "ignored" / "secret.txt").write_text("not recorded")

    record, diff = provenance.git_state(repo)

    assert record["dirty"] is True
    assert b"-x = 1" in diff and b"+x = 2" in diff
    assert record["diff_sha256"] == hashlib.sha256(diff).hexdigest()
    assert record["untracked"] == {"new.py": hashlib.sha256(b"y = 3\n").hexdigest()}
    # The diff can be applied to the recorded commit to get the exact code back.
    (repo / "code.py").write_text("x = 1\n")
    (repo / "patch.diff").write_bytes(diff)
    git("apply", "patch.diff", cwd=repo)
    assert (repo / "code.py").read_text() == "x = 2\n"


@needs_git
def test_untracked_files_alone_make_the_tree_dirty(repo):
    (repo / "notes.py").write_text("z = 1\n")
    record, diff = provenance.git_state(repo)
    assert record["dirty"] is True and diff == b"" and "notes.py" in record["untracked"]


def test_outside_a_repository_the_record_says_so(tmp_path):
    assert provenance.git_state(tmp_path) == ({"available": False}, b"")


# --- Evaluator, benchmark, prompt, environment -------------------------------------------


def test_evaluator_identity_is_stable_and_names_its_files():
    first, second = provenance.evaluator_identity(), provenance.evaluator_identity()
    assert first == second
    assert first["version"] == provenance.EVALUATOR_VERSION
    assert set(first["files"]) == {"scoring.py", "dataset.py", "runner.py", "rescore.py"}


def test_benchmark_identity_matches_the_older_hash_and_counts_splits(tmp_path):
    path = tmp_path / "q.jsonl"
    records = [
        {"id": "a", "question": "A?", "answerable": False, "split": "development"},
        {"id": "b", "question": "B?", "answerable": False, "split": "held_out"},
        {"id": "c", "question": "C?", "answerable": False, "split": "held_out"},
    ]
    # Bytes, not write_text: on Windows write_text already turns "\n" into "\r\n".
    path.write_bytes(("\n".join(json.dumps(r) for r in records) + "\n").encode())
    identity = provenance.benchmark_identity(path, load_questions(path))
    assert identity["sha256"] == file_sha256(path)  # comparable with historical runs
    assert identity["by_split"] == {"development": 1, "held_out": 2}
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    crlf = provenance.benchmark_identity(path, load_questions(path))
    assert crlf["sha256_normalised"] == identity["sha256_normalised"]  # Windows vs Linux


def test_prompt_identity_changes_with_the_answer_style():
    plain = provenance.prompt_identity("opsmind_cites")
    cited = provenance.prompt_identity("model_cites")
    assert plain == provenance.prompt_identity("opsmind_cites")
    assert plain["system_prompt_sha256"] != cited["system_prompt_sha256"]
    assert plain["layout_sha256"] != cited["layout_sha256"]
    assert "policy passages" in plain["system_prompt"]


def test_environment_lists_library_versions():
    env = provenance.environment()
    assert env["python"].count(".") == 2
    assert env["packages"]["numpy"] == np.__version__


# --- Index ------------------------------------------------------------------------------


def write_document(folder, name, body, classification="synthetic"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text(f"1. Rules\n{body}\n", encoding="utf-8")
    meta = {"document_id": name.upper(), "title": name, "version": "1"}
    meta["classification"] = classification
    (folder / f"{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def fingerprint(folder):
    chunks = [c for d in load_directory(folder) for c in chunk_by_section(d)]
    return provenance.index_identity(chunks, collection="c", index_format="3")


def test_index_fingerprint_changes_when_a_document_or_its_label_changes(tmp_path):
    folder = tmp_path / "docs"
    write_document(folder, "leave", "Employees receive 20 days.")
    write_document(folder, "travel", "Hotels up to EUR 180.")
    first = fingerprint(folder)
    assert first == fingerprint(folder)
    assert first["chunks"] == 2 and len(first["documents"]) == 2

    write_document(folder, "leave", "Employees receive 25 days.")
    edited = fingerprint(folder)
    assert edited["fingerprint"] != first["fingerprint"]

    write_document(folder, "leave", "Employees receive 25 days.", classification="internal")
    assert fingerprint(folder)["fingerprint"] != edited["fingerprint"]


def test_index_fingerprint_does_not_depend_on_order(tmp_path):
    folder = tmp_path / "docs"
    write_document(folder, "a", "First.")
    write_document(folder, "b", "Second.")
    chunks = [c for d in load_directory(folder) for c in chunk_by_section(d)]
    forward = provenance.index_identity(chunks, collection="c", index_format="3")
    backward = provenance.index_identity(chunks[::-1], collection="c", index_format="3")
    assert forward == backward


# --- Model identity ----------------------------------------------------------------------


def test_ollama_reports_the_digest_of_the_weights_behind_the_tag():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen2.5:1.5b", "digest": "aaa"},
                    {"name": "qwen2.5:3b", "model": "qwen2.5:3b", "digest": "357c53fb"},
                ]
            },
        )

    generator = OllamaGenerator("qwen2.5:3b", transport=httpx.MockTransport(handler))
    assert generator.model_digest() == "357c53fb"
    assert OllamaGenerator("other", transport=httpx.MockTransport(handler)).model_digest() is None
    broken = OllamaGenerator(
        "qwen2.5:3b", transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    assert broken.model_digest() is None  # never stops an evaluation


def test_hosted_generator_records_the_model_that_actually_answered():
    from opsmind.generation.openai_compatible import OpenAICompatibleGenerator
    from opsmind.security import PayloadGuard

    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3.8-27b-0412",
                "system_fingerprint": "fp_abc123",
                "choices": [{"message": {"content": "Hi."}, "finish_reason": "stop"}],
                "usage": {},
            },
        )

    generator = OpenAICompatibleGenerator(
        "qwen/qwen3.8-27b",
        base_url="https://api.example.test/v1",
        api_key="k",
        transport=httpx.MockTransport(handler),
        payload_guard=PayloadGuard.unchecked("no documents"),
    )
    settings = generator.generate([Message("user", "Hi")], max_tokens=5).settings
    assert settings["served_model"] == "qwen/qwen3.8-27b-0412"
    assert settings["system_fingerprint"] == "fp_abc123"


# --- A whole evaluation run ---------------------------------------------------------------


class WordHashEncoder:
    def encode(self, texts):
        return np.vstack([self.encode_one(text) for text in texts])

    def encode_one(self, text):
        vector = np.zeros(128, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 128] += 1.0
        vector[0] += 1e-3
        return vector / np.linalg.norm(vector)


@pytest.fixture
def local_run(monkeypatch, tmp_path):
    """A complete `opsmind eval` with a mocked local Ollama and a stand-in embedder."""
    docs = tmp_path / "docs"
    write_document(docs, "leave", "Eligible employees receive 20 days of annual leave.")
    write_document(docs, "travel", "Hotel costs are reimbursed up to EUR 180 per night.")
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        json.dumps(
            {
                "id": "days",
                "question": "How many days of annual leave?",
                "answerable": True,
                "split": "development",
                "required_facts": [{"name": "20", "all_of": ["20"]}],
            }
        )
        + "\n"
    )

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b", "digest": "d1"}]})
        return httpx.Response(
            200, json={"message": {"content": "Eligible employees receive 20 days."}, "done": True}
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **k: real_client(*a, **{**k, "transport": httpx.MockTransport(handler)}),
    )
    monkeypatch.setattr(
        "opsmind.retrieval.embeddings.Embedder.load",
        staticmethod(lambda *a, **k: WordHashEncoder()),
    )
    monkeypatch.setenv("OPSMIND_LLM_API_KEY", "sk-must-never-be-saved")
    # Explicit values: environment variables (VS Code's Testing tab loads .env) must not
    # change what this test checks.
    settings = Settings(
        _env_file=None,
        documents_dir=docs,
        index_dir=tmp_path / "index",
        answer_backend="ollama",
        ollama_model="qwen2.5:3b",
        ollama_url="http://localhost:11434",
        verify_answers=False,
        answer_cache=False,
        top_k=2,
    )
    assert cli.run_index(settings) == 0

    def run(git_record=({"available": False}, b""), **overrides):
        nonlocal settings
        settings = settings.model_copy(update=overrides)
        monkeypatch.setattr(cli, "git_state", lambda: git_record)
        out = tmp_path / "out"
        before = set(out.iterdir()) if out.exists() else set()
        assert cli.run_eval(settings, questions, None, 2, None, out_root=out) == 0
        (folder,) = set(out.iterdir()) - before
        return folder

    return run


def test_a_run_records_every_part_of_its_provenance(local_run, capsys):
    folder = local_run()
    report = json.loads((folder / "summary.json").read_text())
    p = report["run"]["provenance"]
    assert set(p) == {
        "version",
        "code",
        "evaluator",
        "benchmark",
        "index",
        "prompt",
        "model",
        "egress",
        "settings",
        "environment",
    }
    assert p["index"]["chunks"] == 2 and p["index"]["available"] is True
    assert p["model"]["ollama_digest"] == "d1"
    assert p["egress"] == {
        "sends_outside": False,
        "allowed_classifications": ["public", "synthetic"],
        "passages_not_cleared": None,
    }
    assert p["benchmark"]["questions"] == 1
    assert report["run"]["questions_sha256"] == p["benchmark"]["sha256"]  # old field kept

    result = json.loads((folder / "results.jsonl").read_text().splitlines()[0])
    assert [r["rank"] for r in result["retrieved"]] == [1, 2]
    assert result["retrieved"][0]["chunk_id"] == "LEAVE:1:0"
    assert result["retrieved"][0]["classification"] == "synthetic"
    assert result["generation_settings"]["num_predict"] == 256


def test_secrets_are_never_written(local_run):
    folder = local_run(ollama_url="http://admin:pw-must-not-leak@localhost:11434")
    for path in folder.iterdir():
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "sk-must-never-be-saved" not in text and "pw-must-not-leak" not in text


@pytest.mark.parametrize(
    ("url", "recorded"),
    [
        ("http://localhost:11434", "http://localhost:11434"),
        ("https://user:s3cret@api.example.test/v1", "https://***@api.example.test/v1"),
        ("http://token@[::1]:11434/x", "http://***@[::1]:11434/x"),
    ],
)
def test_credentials_in_urls_are_not_recorded(url, recorded):
    assert provenance.redact_url(url) == recorded


def test_a_dirty_tree_saves_the_diff_and_warns(local_run, capsys):
    diff = b"diff --git a/x b/x\n-old\n+new\n"
    record = {"available": True, "commit": "abc", "dirty": True, "diff_sha256": "h"}
    folder = local_run((record, diff))
    assert (folder / "code.diff").read_bytes() == diff
    assert "uncommitted changes" in capsys.readouterr().out


def test_two_runs_on_identical_inputs_have_identical_provenance(local_run):
    first = json.loads((local_run() / "summary.json").read_text())["run"]["provenance"]
    second = json.loads((local_run() / "summary.json").read_text())["run"]["provenance"]
    assert first == second
