# Progress

What changed and what was verified, newest first. Each entry records only
results confirmed by command output.

## 2026-12-04 — Phase 2 started: document models and chunker

Done:

- Copied the synthetic Nexora leave policy from `opsmind-old` to
  `data/sample/nexora_leave_policy_v1.txt`.
- Added `src/opsmind/models.py` with frozen dataclasses `Document` and
  `Chunk`, replacing the legacy dictionaries.
- Ported the section chunker to `src/opsmind/ingestion/chunking.py`. It
  keeps every character, records exact start/end offsets, and builds chunk
  IDs as `document_id:version:index`.
- Added `tests/test_chunking.py` (9 tests; the legacy chunker had none).

Verified:

- `ruff check .`: all checks passed. `ruff format --check .`: 9 files formatted.
- `pytest`: 10 passed. The Nexora policy splits into the expected 6 sections.
- Commits `fd0fea7` (sample policy) and `2fe2af7` (models, chunker, tests),
  pushed.
- CI runs #1 and #2 green (about 15 s each).

## 2026-12-04 — Phase 1: foundation complete

Done:

- Created the Git repository `opsmind-ai` with branch `main` and a Python
  3.12.7 virtual environment in `.venv`.
- Added `.gitignore` (virtual environment, secrets, caches, run outputs,
  vector index, model files, private documents) and `.gitattributes`
  (LF line endings).
- Added shared VS Code settings and recommended extensions (Python, Pylance,
  Ruff).
- Added `pyproject.toml` (project metadata, dev dependencies, Ruff and pytest
  settings), `README.md`, the `src/opsmind` package and a smoke test.
- Installed the project in editable mode, so `import opsmind` works without
  path changes.
- Pushed to the private GitHub repository `dev-18-hackz/opsMind_AI`.
- Added a GitHub Actions workflow that runs Ruff and pytest on every push.

Verified:

- `pip install -e ".[dev]"` installed opsmind 0.1.0, pytest 9.2.0, ruff 0.17.6.
- `ruff check .`: all checks passed. `ruff format --check .`: 3 files formatted.
- `pytest`: 1 passed.
- Push succeeded: commits `11c42e3`, `ff636ae`, `ab74834`, `5d25f9a`,
  `08aa8f3`.

Also recorded:

- First CI runs green.
- Hardware. Office PC: i5-14400F, 16 GB RAM, GT 610 (unusable for
  Ollama), so CPU-only. Personal laptop: HP Omen 16, i7-14650HX, 16 GB RAM,
  RTX 4060 Laptop GPU, which suits larger models. Laptop setup still to do.

## 2026-12-02 — Restart decision and tool setup

- Reviewed the legacy Colab project. The core modules were sound, but the
  workflow (installer uploads, backup folders, a 125-page notebook, stale
  docs, GitHub four weeks behind Drive) was not maintainable.
- Decided on a fresh repository built like an enterprise project, reusing
  legacy code where useful.
- Installed Git 2.56.1, VS Code and Python 3.12.7 alongside the system
  Python 3.15.
- Unpacked the latest Drive snapshot to
  `C:\Users\tushar.mandal\Projects\opsmind-old` as a read-only reference
  (11 source modules, 5 test files).
