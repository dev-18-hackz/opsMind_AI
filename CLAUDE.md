# CLAUDE.md — working context for OpsMind

Read this first at the start of every session. Update it whenever a milestone
finishes or a decision changes. Keep it short and current; the dated history
lives in `PROGRESS.md`.

## What OpsMind is

A retrieval-augmented generation (RAG) assistant that answers questions from
internal policy documents and shows the exact source passages behind each
answer. Portfolio project built to enterprise standards and meant to be
deployed. Documents are indexed for retrieval; no LLM is trained.

## How we work

- Owner: Tushar Mandal (GitHub `dev-18-hackz`). Learning while building.
- One step at a time: what and why, exact file paths, complete code, commands,
  expected output. Tushar runs it and pastes the output; Claude checks it
  before moving on.
- Never claim something works without Tushar's output as evidence.
- Claude has access to `C:\Users\tushar.mandal\Projects` through the desktop
  link (read files, write files). Tushar still runs commands and commits.
- Prefer free and open-source tools. Discuss paid services and major
  architecture changes before adopting them.
- Never commit secrets or real company documents.
- Update `CLAUDE.md` and `PROGRESS.md` at each milestone and commit them.

## Environment

- Windows office laptop, PowerShell inside VS Code.
- Project: `C:\Users\tushar.mandal\Projects\opsmind-ai` (kept outside
  OneDrive on purpose).
- Python 3.12.7 in `.venv`. The system default is Python 3.15, which is too
  new for the ML libraries; never use it for this project.
  Recreate with `py -3.12 -m venv .venv`, then
  `python -m pip install -e ".[dev]"`.
- Git 2.56.1, branch `main`. Remote: `https://github.com/dev-18-hackz/opsMind_AI`
  (private). Commit identity is set per repository, not globally.
- VS Code extensions: Python, Pylance, Ruff, GitHub Actions.
- Network allows PyPI downloads without proxy settings.
- Hardware (RAM, GPU): not yet recorded. Ask before choosing an Ollama model.

## Conventions

- `src` layout: code in `src/opsmind/`, tests in `tests/`, run with pytest.
- Ruff for linting and formatting; line length 100; rules E, W, F, I, B, UP, SIM.
- LF line endings everywhere (`.gitattributes`, VS Code `files.eol`).
- Conventional Commits: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `chore:`, `ci:`.
- Before every commit: `ruff check .`, `ruff format --check .`, `pytest`.
- CI (`.github/workflows/ci.yml`) runs the same three checks on push to
  `main` and on pull requests.
- Ignored by Git: `.venv`, `.env`, `artifacts/`, `logs/`, `data/index/`,
  `data/private/`, model files. Real documents go in `data/private/` only.

## Target architecture

```text
opsmind-ai/
├── pyproject.toml, README.md, CLAUDE.md, PROGRESS.md
├── .env.example            settings template (real .env never committed)
├── src/opsmind/
│   ├── config.py           all settings in one place
│   ├── ingestion/          load and chunk documents
│   ├── retrieval/          embeddings and ChromaDB
│   ├── generation/         LLM behind an interface (Ollama first)
│   ├── pipeline.py         retrieve -> generate -> cite
│   └── api/                FastAPI service
├── tests/
├── data/  evals/  docs/
├── Dockerfile
└── .github/workflows/
```

Planned stack: sentence-transformers MiniLM with a pinned revision, ChromaDB
(persistent), Ollama for local generation, FastAPI, a simple web UI, Docker.

## Roadmap

1. Foundation: repo, venv, tooling, CI. **Done.**
2. Ingestion and retrieval, ported from the legacy code with tests. **Next.**
3. Generation with Ollama.
4. FastAPI service.
5. Evaluation set: 30+ questions across several documents.
6. Web UI.
7. Docker and deployment.

## Legacy project (reference only, never edit)

- Local copy: `C:\Users\tushar.mandal\Projects\opsmind-old` (Google Drive
  snapshot, latest work up to 23 Nov 2026).
- Old GitHub repo `OpsMind-AI` is out of date (28 Oct 2026).
- Worth porting: `ingestion/chunking.py` (keeps character offsets),
  `retrieval/embeddings.py` (pinned revision, no silent truncation),
  `retrieval/vector_search.py` (NumPy reference ranking),
  `retrieval/chroma_store.py`, `generation/evidence_extraction.py` (strict
  quote validator), `generation/extraction_service.py`,
  `generation/evidence_display.py`, their tests,
  `data/sample/nexora_leave_policy_v1.txt`, `evals/questions.jsonl`.
- Do not port: the `apply_*.py` installer workflow, `sys.path.insert` hacks,
  the 15 `check_*.py` scripts, Colab paths, hardcoded document metadata.

## Lessons from the legacy project

- Hugging Face generation inherited a repetition penalty above 1.0, which
  penalises copying evidence text. Always set decoding options explicitly and
  record the effective settings with each run.
- Qwen2.5-1.5B failed small inference steps ("deducted" vs "separate").
  Do not tune prompts endlessly against six questions.
- Quote extraction selected too little (required-fact coverage 4/8). Compare
  any LLM step against a no-LLM baseline (show the top chunk) first.
- Invalid model output is never treated as an abstention.
- Citation parsing must handle forms like `[S1, S2]`.
- Results on one document and six questions are not evidence of quality.

## Current state

Last updated: 2026-12-04.

- Phase 1 complete. Latest commit `08aa8f3` (CI workflow), pushed.
- First CI run result: waiting for Tushar to confirm green.
- Next step: Phase 2 — add the sample policy document and port the chunker
  with pytest tests.
