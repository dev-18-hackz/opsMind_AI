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
- Claude has access to `C:\Users\tushar.mandal\Projects\opsmind-ai` through
  the desktop link (read files, write files). In a new chat Claude asks for
  folder access again. Tushar still runs commands and commits.
- Workflow: Claude copies the repo into its sandbox (Python 3.12, same
  library versions), makes and tests the change there (Ruff, fast and
  integration tests with the real search model), writes the changed files
  to the PC (refusing to overwrite a file that changed since it was copied),
  and updates `CLAUDE.md`/`PROGRESS.md` both in the claude.ai project and in
  the repo. Tushar reviews the diff in VS Code Source Control, runs checks,
  commits.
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
  `python -m pip install -e ".[dev]" -c constraints.txt` (exact versions;
  `pytest` fails if the installed ones differ).
- Git 2.56.1, branch `main`. Remote: `https://github.com/dev-18-hackz/opsMind_AI`
  (private). Commit identity is set per repository, not globally.
- VS Code extensions: Python, Pylance, Ruff, GitHub Actions.
- Network allows PyPI downloads without proxy settings.
- Office PC (`vizva-pc`): Intel i5-14400F (10 cores, 16 threads), 16 GB RAM
  with about 10 GB already in use by other programs, NVIDIA GeForce GT 610
  (2 GB, 2018 driver; too old for Ollama). Ollama runs CPU-only here.
- Temporary office PC from 2026-12-07 (the i5-14400F PC was faulty; IT will
  replace it; device name still `vizva-pc`): Intel i7-8665U (4 cores /
  8 threads), 16 GB DDR4-2400 in one of two slots, Intel UHD 620. Free
  memory varies: 2.6 GB on 2026-12-07, 5.3 GB on 2026-12-08. qwen2.5:3b:
  6.1 tok/s writing, 26 tok/s reading. A 7B model (~4.7 GB) does not fit
  comfortably and would be very slow. Timings from this PC are not
  comparable with others.
- Personal laptop: HP Omen 16 (1096tx), Intel Core i7-14650HX, 16 GB RAM,
  NVIDIA RTX 4060 Laptop GPU (8 GB VRAM expected; confirm). Can run 7B-8B
  models on the GPU; needed for Stage 3 (model comparison, repeated evals).
- The same GitHub repository is cloned on both machines. The model name
  comes from settings (`.env`), so each machine can use a different model
  without code changes.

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
  `data/private/`, `data/cache/`, model files. Real documents go in
  `data/private/` only.
- Evaluation discipline: tune on `development` questions only; run
  `held_out` only to check a finished change, never fix prompts or settings
  for a held-out failure, and record every held-out run in PROGRESS.md.
  Repeat runs (3x) before trusting a difference.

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
│   ├── evaluation/         question set scoring and runner
│   └── api/                FastAPI service (after the accuracy work)
├── tests/
├── data/  evals/  docs/
├── Dockerfile
└── .github/workflows/
```

Planned stack: sentence-transformers MiniLM with a pinned revision, ChromaDB
(persistent), Ollama for local generation, FastAPI, a simple web UI, Docker.

## Roadmap

Decision 2026-12-07 (Tushar): accurate and enterprise-level before any API
or deployment. Every stage ends with a measured check.

1. Foundation, ingestion and retrieval, generation with Ollama, evaluation
   runner, passages shown first, answer cache. **Done** (Phases 1-3).
2. Stage 1, a real test set. **Done** (Step 28, commit `f989f5d`):
   6 documents, 61 questions, 24 held out. Baseline qwen2.5:1.5b: 36, 35,
   34/61.
3. Stage 2, retrieval and what the model sees. **Step 29 done** (commit
   `3fa55f5`): document title and version in each passage, current versions
   only. qwen2.5:3b: 48-49/61 in four runs (held out 14-15/24). Later:
   hybrid search (BM25 + vector), a CPU re-ranker; retrieval now causes only
   1 of 12 failures.
4. Stage 3, catching wrong answers. **Step 30 done** (commit `c5b6fca`):
   per-sentence meaning check (NLI, MoritzLaurer/DeBERTa-v3-base-mnli-
   fever-anli) flags 18/23 wrong answers offline (word overlap: 3/23) and
   about 1 in 5 correct ones; on the PC every wrong 3B answer was flagged at
   the false sentence. 3B: 52-53/61 (held out 16-17/24). Step 31
   experiments (title in the index, answer-first prompt, self-correction,
   quoting conditions) gave nothing worth keeping with 3B. **Step 32 done**
   (commit `4de0817`): hosted answer model via an OpenAI-compatible API
   (Groq, qwen/qwen3.8-27b): 58/61 twice (held out 21/24, no forbidden
   claim, ~2-3 s; all PASS figures measured with a lenient grader, see
   below).
   **Stabilization milestone (from 2026-12-09, before Step 33)**: no new
   features or models until it is done. Stage 1 audit:
   `docs/audit/2026-12-09-stage1-audit.md`. Order: fix the hosted-model
   guard (**done 2026-12-09, verified on the PC**:
   `docs/security/2026-12-09-egress-guard.md`); record run provenance (**done 2026-12-09, verified on the PC**:
   `evals/README.md`); lock dependencies (**done 2026-12-09, PC
   matches the lock**; CI not yet seen: `constraints.txt`);
   evaluator v2 (**done 2026-12-09, verified on the PC**:
   `docs/audit/2026-12-09-evaluator-v2.md`; `evals/questions_v2.jsonl`,
   v1 file frozen, `opsmind rescore`); independent
   claim-level labels and an NLI confusion matrix; validator experiments;
   oracle experiments; a new sealed test collection. Withdrawn: recalibrating
   NLI thresholds for the 27B model and multi-passage NLI as the next step.
5. Stage 4, enterprise basics: PDF and Word ingestion with page numbers,
   versions and effective dates, per-document access control, audit log,
   structured logging, locked dependencies, type checking, security
   scanning, coverage.
6. Then FastAPI service, web UI, Docker and deployment.

## Legacy project (reference only, never edit)

- Local copy: `C:\Users\tushar.mandal\Projects\opsmind-old` (Google Drive
  snapshot, latest work up to 23 Nov 2026). Old GitHub repo `OpsMind-AI`
  is out of date.
- Still worth porting: `generation/evidence_extraction.py` (strict quote
  validator) and its tests.
- Do not port: the `apply_*.py` installer workflow, `sys.path.insert` hacks,
  the 15 `check_*.py` scripts, Colab paths, hardcoded document metadata.

## Lessons

- Always set decoding options explicitly and record them with each run.
- Compare any LLM step against a no-LLM baseline (show the top passage).
- Invalid model output is never treated as an abstention.
- Word overlap shows a sentence reuses the passage's words, not that it
  agrees with it.
- A score threshold cannot reject off-topic questions (their top scores
  overlap with real answers).
- Development questions written alongside the system flatter it: held-out
  retrieval was 14/21 right-section-first versus 30/33 on development.
- Single runs vary; repeat before drawing conclusions.
- A 3B model does not take extra instructions well: "start with Yes/No"
  and "rewrite the flagged sentence" both made it fall back to the refusal
  sentence. Test prompt changes before adopting them.
- Read answers, not only scores: wrong answers can pass a narrow grader
  (trv-003).
- Never edit a question file that saved runs refer to; add a new version
  and re-score (`opsmind rescore`). A grader change is checked by its
  leniency probes and by reading every saved answer whose verdict changes.
- VS Code's Testing tab loads `.env` into the test process; the terminal's
  `pytest` does not. Tests must set every setting they depend on explicitly
  (a provenance test passed in the terminal and failed in the Testing tab
  because `.env` selects qwen2.5:1.5b).

## Current state

Last updated: 2026-12-09 (evaluator v2; lock file; eval provenance; security fix for audit F4).

- Modules: `models.py`, `config.py`, `ingestion/` (chunking, loader),
  `retrieval/` (embeddings, vector_store, chroma_store, retriever),
  `generation/` (base, ollama, openai_compatible, answer, attribution,
  verification, cache),
  `evaluation/` (dataset, scoring, runner, provenance, rescore), `cli.py`
  (`index`, `search`, `ask`, `chat`, `eval`, `rescore`, `cache info|clear`).
- Egress-guard fix and audit committed 2026-12-09 (after Step 32's
  `4de0817`); eval provenance verified on the PC, not yet committed.
  346 fast and 9 integration tests, confirmed on the PC 2026-12-09
  (evaluator v2, provenance and lock file not yet committed);
  `pytest -m hosted` (needs the Groq key in `.env`) passes. Index
  format 3 (run `opsmind index` after pulling). The meaning-check model (~370 MB) is downloaded on the PC.
  Pytest markers `integration` (real embedding model) and `ollama` (needs
  Ollama running) are skipped by default.
- Installed versions (office PC): torch 2.15.0+cpu, sentence-transformers
  6.3.0, transformers 5.26.0, numpy 2.5.5, chromadb 1.5.9. Ollama 0.40.21;
  models `qwen2.5:3b` and `qwen2.5:1.5b`.
- Documents (`data/sample/`, all synthetic): leave, expenses, travel v1.0
  (superseded) and v2.0 (current), security, gifts. 41 sections; 34 are
  indexed (superseded versions left out unless
  `OPSMIND_INDEX_SUPERSEDED=true`). Index in
  `data/index`, answer cache in `data/cache/` (both git-ignored); after
  changing documents run `opsmind index` (the cache key includes passage
  text, so old answers are not reused).
- Questions: `evals/questions.jsonl`, 61 (37 development, 24 held out,
  10 to refuse), with `document_id`/`document_version` per question.
- Default answer style `opsmind_cites`: OpsMind cites a sentence only if
  the meaning check confirms it (word overlap if `verify_answers` is off);
  refusals recognised by meaning. Recommended model qwen2.5:3b;
  `.env` on the temporary PC may still say 1.5B.
- Results on 61 questions: 1.5B on Step 28 34-36; 3B on Step 29 48-49;
  3B on Step 30 52-53 (the gain is scoring, not better answers), 12-14 s;
  Groq qwen/qwen3.8-27b on Step 32 58/61 twice, 2-3 s (meaning check
  included).
- Priority (Tushar, 2026-12-08): accuracy first, speed later. Answer model
  choice: `OPSMIND_ANSWER_BACKEND=ollama` (local) or `openai_compatible`
  (Groq, key `OPSMIND_LLM_API_KEY` in `.env` only). Never send real
  documents through a free tier. Passages go to a hosted or remote model
  only if their `.meta.json` classification is in
  `OPSMIND_OUTSIDE_ALLOWED_CLASSIFICATIONS` (default public, synthetic) and
  the source file is unchanged since indexing; unclassified never. Model choice is set with `$env:OPSMIND_OLLAMA_MODEL` or
  `.env`; the eval's first line shows which model ran. Do not enable VS
  Code's `python.terminal.useEnvFile` (stale copies of `.env` override it).
- Known problems, all seen in real runs or measurements:
  - (Audit 2026-12-09) The PASS grader is lenient: 6 of 51 answerable
    questions pass with "No, that is not allowed." / "Yes, that is
    allowed."; 3B gift-003 passed while stating a false rule. All
    historical PASS numbers are upper bounds; the held-out split has been
    used for decisions and is now validation, not a final test.
  - (Fixed 2026-12-09, verified on the PC) The hosted-model guard checked the
    documents folder name, not the index. Now two layers check each
    passage's classification and source file (see the security record).
    Known cost: a phrase of 8+ words shared with a private document blocks a
    public passage; keep private documents in a separate index.
  - (Audit) `opsmind index` deletes the old index before building. (Lock
    file added, pending PC and CI checks.) (Run records now include uncommitted changes and retrieved
    passages, verified on the PC.)
  - (Audit) The answer cache is keyed by model settings, prompt, retrieved
    passages and normalised question; the department A/B problem does not
    occur (demonstrated).
  - With the 27B model the meaning check flagged 11 answers (13 sentences)
    that the grader passed. The audit found most are NLI errors on the right
    passage or contradictions from an unrelated passage, but gift-002's flag
    is correct (answer right, deciding passage not retrieved). Not yet
    independently labelled; thresholds are not the fix.
  - The meaning check flags about 1 in 5 correct answers (sentences that
    apply a rule to the asker, or combine two documents) and misses
    "Yes, ..." answers whose rest is true and off-topic answers copied from
    a real passage (seen with 1.5B). Earlier: about 15 of 61 1.5B
    answers wrong yet "supported" ("full 20 days"; "carry forward
    provided it is written approval from HR").
  - Off-topic questions answered (salary hike).
  - Retrieval: carry-forward ranked second for "unused holiday days";
    gifts questions pull in the expenses "Receipts" section.
  - Minor: the cache line reports model time only.
- Goal set by Tushar: fast and reliable on slow laptops too. Claims must
  state hardware and question set. Server deployment is the real fix for
  slow end-user machines.
- Decision (2026-12-04): no Docker until the deployment stage.
- Testing pattern: fake model objects for fast tests;
  `@pytest.mark.integration` for anything needing a real model or service.
- Code style: plain dataclasses, clear error messages naming the file,
  field or position at fault.

## Laptop setup (Step 22, not yet done; needed before Stage 3)

1. Install Git (default editor VS Code, branch `main`, Git Credential
   Manager), Python 3.12.x (not 3.15), VS Code with Python, Pylance, Ruff.
2. Folder outside OneDrive, e.g. `C:\Users\<name>\Projects`;
   `git clone https://github.com/dev-18-hackz/opsMind_AI.git opsmind-ai`
3. In the repo: `git config user.name "Tushar Mandal"` and
   `git config user.email "97868965+dev-18-hackz@users.noreply.github.com"`.
4. `py -3.12 -m venv .venv`, select it in VS Code,
   `python -m pip install -e ".[dev]"`.
5. Check: `ruff check .`, `pytest`, `pytest -m integration`,
   `opsmind index`, `opsmind search "..."`.
6. Install Ollama, `ollama pull qwen2.5:3b`, `nvidia-smi` (confirm 8 GB
   VRAM), measure with `ollama run qwen2.5:3b --verbose "..."`; then a 7B.
7. `pytest -m ollama`.
8. Link the desktop app to the laptop and grant the project folder.
9. Copy `opsmind-old` too if the quote validator is ported there.
