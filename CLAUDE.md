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
- Office PC (`vizva-pc`): Intel i5-14400F (10 cores, 16 threads), 16 GB RAM
  with about 10 GB already in use by other programs, NVIDIA GeForce GT 610
  (2 GB, 2018 driver; too old for Ollama). Ollama runs CPU-only here, so
  1.5B-3B models are the realistic choice; 7B-class models are likely too slow
  and too tight on RAM. Measure speed before deciding.
- Temporary office PC from 2026-12-07 (the i5-14400F PC was faulty; IT will
  replace it; device name still `vizva-pc`): Intel i7-8665U (2019 low-power
  laptop CPU, 4 cores / 8 threads), 16 GB DDR4-2400 single slot with only
  ~2.6 GB free, Intel UHD 620. Ollama qwen2.5:3b here: 6.1 tok/s writing,
  26 tok/s reading. Timings from this PC are not comparable with others;
  use `OPSMIND_OLLAMA_MODEL=qwen2.5:1.5b` in `.env` if answers are too slow.
- Personal laptop: HP Omen 16 (1096tx), Intel Core i7-14650HX (user said
  "i5"; the 14650HX is sold as an i7), 16 GB RAM, NVIDIA RTX 4060 Laptop GPU
  (8 GB VRAM expected; confirm). Can run 7B-8B models fully on the GPU, so it
  is the main machine for generation work and model comparisons.
- Plan: the same GitHub repository is cloned on both machines. The model name
  comes from settings (`.env`), so the office PC can use a small CPU model and
  the laptop a larger GPU model without code changes. The laptop still needs
  Git, Python 3.12, VS Code and Ollama installed (same steps as the office PC).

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
2. Ingestion and retrieval, ported from the legacy code with tests. **Done.**
3. Generation with Ollama. **Mostly done:** `OllamaGenerator`,
   `AnswerService`, `opsmind ask`. Remaining: laptop GPU speed measurement.
   (An evaluation runner is moved forward from Phase 5; see Current state.)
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

Last updated: 2026-12-07.

- Phase 1 complete; CI green.
- Phase 2 complete. Modules: `models.py` (Document, Chunk, SearchHit),
  `config.py` (Settings), `ingestion/chunking.py`, `ingestion/loader.py`,
  `retrieval/embeddings.py` (Embedder), `retrieval/vector_store.py`
  (InMemoryVectorStore), `retrieval/chroma_store.py` (ChromaVectorStore,
  delete_collection), `retrieval/retriever.py` (build_index, Retriever,
  protocols), `cli.py` (`opsmind index`, `opsmind search`).
- 75 fast tests + 8 integration tests pass. Latest code commit `159dee3`.
- Installed versions (office PC): torch 2.15.0+cpu, sentence-transformers
  6.3.0, transformers 5.26.0, numpy 2.5.5, chromadb 1.5.9, pydantic-settings
  2.x. The legacy retrieval baseline is reproduced with these versions.
- Sample data: `data/sample/nexora_leave_policy_v1.txt` + `.meta.json`.
  Index saved in `data/index` (git-ignored).
- Known retrieval weakness: "unused holiday days" question ranks the
  carry-forward section second. Address with hybrid search later, measured.
- Small polish to do later: README usage section; quieter model-loading
  output (progress bar and HF token warning) in the CLI.
- Phase 3 started. Ollama 0.40.21 installed on the office PC (local only,
  no account); models `qwen2.5:3b` (10.9 tok/s writing) and `qwen2.5:1.5b`
  (20.5 tok/s). Default for development: `qwen2.5:3b`. 3-second answers
  need the laptop GPU.
- Done (Step 21): `generation/base.py` and `generation/ollama.py`
  (`OllamaGenerator`, explicit decoding settings). 86 fast tests pass;
  9 deselected (8 `integration`, 1 `ollama`). Latest commit `ca955eb`.
- Pytest markers: `integration` (real embedding model) and `ollama` (needs
  the Ollama app running with `qwen2.5:3b`); both skipped by default.
- Done (Step 23, 2026-12-07, office PC): `generation/answer.py`
  (`AnswerService`, statuses, citation parsing, `NOT_COVERED` sentence) and
  `opsmind ask`. 115 fast tests pass; 10 deselected. Latest code commit
  `edc79c7`. Manual review of 5 questions: all factually correct; weaknesses
  are over-citation, citations grouped at the end, one omitted exception.
  Details in PROGRESS.md. Answers take 8-16 s on the office PC.
- Since Step 23, Claude writes changed files directly into the project via
  the desktop link (after testing them in its sandbox mirror of the repo);
  Tushar reviews the diff in VS Code Source Control, runs checks, commits.
- Done (Step 24, 2026-12-07): `opsmind chat` (models loaded once, Ollama
  model preloaded), streamed answers with "first words after" timing, Ollama
  `keep_alive` (setting `ollama_keep_alive`, default 30m), timing breakdown
  (load / read / write) in `Generation`, embedding model loaded from the
  local copy first (no internet check, no progress bar or HF warning).
  130 fast tests pass; 10 deselected. Commit `7b4afc5`.
- The laptop was not set up over the weekend; Step 22 (below) still pending.
- Done (Step 25): `opsmind eval` with 13 questions (`evals/questions.jsonl`,
  regex facts), scoring in `src/opsmind/evaluation/`. Commit `7b4680f`.
  Strict PASS measure added afterwards (160 tests). First qwen2.5:1.5b
  results in PROGRESS.md: facts mostly right, citation format poor, one
  invented calculation, run-to-run variation.
- `.env` on the temporary PC sets `OPSMIND_OLLAMA_MODEL=qwen2.5:1.5b`.
  Use `$env:OPSMIND_OLLAMA_MODEL = "..."` for one-off runs (beats `.env`);
  `ollama stop <model>` before switching (2.6 GB free memory).
- qwen2.5:3b baseline done: 10/13 passed in both runs (details in
  PROGRESS.md).
- Done (Step 26, commit `57265ca`): `generation/attribution.py`,
  `answer_style` setting (default `opsmind_cites`: plain prompt, OpsMind
  attaches citations), refusals by meaning, `partly_supported`/`unsupported`
  statuses. Real runs (temporary PC): 1.5B 8/13 three times, 3B 10/13 and
  11/13; after two scoring fixes (Step 26b) 1.5B 9/13, 3B 12/13.
- Done (Step 26b, committed by Tushar): plural/third-person matching in
  attribution (`base_form`), negation-aware leave-009 forbidden pattern.
  200 fast tests.
- Step 27 written to the project (pending Tushar's check and commit):
  passages shown before the answer (`on_evidence` callback; settings
  `evidence_passages` = 2, `evidence_min_score` = 0.3) and an answer cache
  (`generation/cache.py`, SQLite at `data/cache/answers.sqlite3`, git-ignored;
  key = model + decoding settings + exact messages with the question
  normalised; `opsmind cache info|clear`; never used by `opsmind eval`).
  Eval reports "passages shown first" facts (16/16 on today's runs, versus
  13/16 for the top passage and 15/16 for 3B's answers) and passage time.
  225 fast tests. Sentence-level extraction was tried and rejected (8-9/16).
- Known limit: word-overlap attribution cannot detect contradiction. 1.5B's
  "Yes, you receive the full 20 days" got [S1] as "supported" (overlap 0.7).
  Only the eval's forbidden patterns catch it; users see no warning.
  Candidate fix: a small entailment (NLI) check per sentence, measured.
- Recommended default: qwen2.5:3b (quality); 1.5B is about twice as fast but
  drops conditions (HR approval, team coverage) and gave the wrong leave-009
  answer. Remaining shared failure: leave-007 omits "based on team coverage"
  (passed with the old `model_cites` prompt).
- Next (agreed order, 2026-12-07): FastAPI service and a simple web page;
  contradiction check (NLI); more documents and questions (30+, held-out
  split); access control and audit log; Docker and deployment. Development
  can move to the laptop at any point (Step 22 checklist below).
- Goal set by Tushar: fast and reliable on slow laptops too. Honest framing:
  the legacy "~3 s" was a Colab T4 GPU on six questions; new claims must
  state hardware and question set. Server deployment (Phase 4/7) is the
  real fix for slow end-user machines.
- Decision (2026-12-04): no Docker until Phase 7. The venv is enough for
  development; Docker Desktop on Windows needs WSL2 and memory that Ollama
  needs, and GPU passthrough adds setup. Ollama runs natively on Windows.
  Already Docker-ready: env-var settings, LF line endings, Linux CI.
- Testing pattern: fake model objects for fast tests; `@pytest.mark.integration`
  for anything needing a real model or service.
- Claude drafts each step in a sandbox with the same library versions and
  runs Ruff and pytest there before giving it to Tushar.
- Code style: plain dataclasses, clear error messages naming the file,
  field or position at fault.

## Laptop setup (Step 22, not yet done)

Same choices as the office PC unless noted.

1. Install Git (default editor VS Code, branch `main`, Git Credential
   Manager), Python 3.12.x (not 3.15; tick "Add to PATH" only if no other
   Python is installed), VS Code with Python, Pylance, Ruff extensions.
2. Use a folder outside OneDrive, e.g. `C:\Users\<name>\Projects`.
   `git clone https://github.com/dev-18-hackz/opsMind_AI.git opsmind-ai`
3. In the repo: `git config user.name "Tushar Mandal"` and
   `git config user.email "97868965+dev-18-hackz@users.noreply.github.com"`.
4. `py -3.12 -m venv .venv`, select the `.venv` interpreter in VS Code,
   `python -m pip install -e ".[dev]"`. Windows PyPI torch is CPU-only,
   which is fine: embeddings run on CPU; the GPU is used by Ollama.
5. Check: `ruff check .`, `pytest`, `pytest -m integration`,
   `opsmind index`, `opsmind search "..."`.
6. Install Ollama (local only, no account), `ollama pull qwen2.5:3b`,
   `nvidia-smi` (confirm 8 GB VRAM), measure with
   `ollama run qwen2.5:3b --verbose "..."` twice; then try a 7B model.
7. `pytest -m ollama`.
8. Link the desktop app to the laptop and grant access to its Projects
   folder so Claude can read and update files there.
9. `opsmind-old` exists only on the office PC. Later steps port the legacy
   quote validator and `evals/questions.jsonl`, so copy `opsmind-old` to the
   laptop's Projects folder too (USB or the Drive zip), or do those steps on
   the office PC.
