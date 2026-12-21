# OpsMind

**Ask questions about company policy documents and get short answers with a cited source
passage for each sentence.**

OpsMind is a retrieval-augmented generation (RAG) assistant. It finds the passages of a
policy library that answer a question, shows them first, asks a language model to answer
from those passages only, and cites the passage behind each sentence. It runs from the
command line, with a local model (Ollama) or a hosted one (any OpenAI-compatible API; Groq
in testing).

The project is built as a measured, auditable system rather than a demo: every change is
judged on a fixed question set, every evaluation run records exactly what produced it, and
a two-layer guard is designed to keep private documents away from hosted models.

Project page: <https://dev-18-hackz.github.io/opsMind_AI/>

> Status: working command-line tool on synthetic documents. No real company documents
> have been used. An API, web interface and deployment come after the accuracy work.

```text
$ opsmind ask "Can I fly business class to Singapore on a 12-hour flight?"

Policy text (found in 0.01 s):
[S1] Business Travel Policy (NEX-FIN-TRAVEL-001 v2.0) | 3. Flights
    ... Business class is allowed only for flights of more than 10 hours and needs
    approval from the head of department.

Answer, with sources added by OpsMind:
    Yes, you can fly business class on a 12-hour flight, as it is allowed for flights
    of more than 10 hours [S1]. However, this requires approval from the head of
    department [S1].

Time: 0.7 s in total (qwen/qwen3.8-27b @ api.groq.com)
```

(Output shortened; the full output also lists every passage given to the model.)

## Contents

- [How it works](#how-it-works)
- [Results so far](#results-so-far)
- [What has been built](#what-has-been-built)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Project layout](#project-layout)
- [Known limitations](#known-limitations)
- [Future work](#future-work)
- [Documentation](#documentation)

## How it works

```mermaid
flowchart LR
    D[Policy documents<br/>.txt + metadata] --> C[Split by section<br/>exact offsets]
    C --> E[Embed<br/>MiniLM, pinned]
    E --> V[(ChromaDB index)]
    Q[Question] --> R[Search top 3]
    V --> R
    R --> S[Show passages first]
    R --> G{Egress guard<br/>hosted models only}
    G --> M[Answer model<br/>Ollama or Groq]
    M --> A[Attach citations<br/>by word overlap]
    A --> N[Sentence check<br/>NLI, recorded]
    N --> O[Answer + sources]
```

1. **Indexing.** Each document has a metadata file (ID, title, version, status,
   classification). Documents are split at section headings with exact character offsets,
   embedded with a pinned sentence-transformers model, and stored in ChromaDB. Superseded
   versions are left out unless asked for.
2. **Retrieval.** The question is embedded and the top passages are returned. They are shown
   to the user immediately, before the model writes anything.
3. **Egress guard.** Before a passage goes to a model outside the machine, OpsMind re-reads
   its source file and checks its classification and fingerprint, and a second layer scans
   the outgoing request for text from any passage that is not cleared. Unclassified or
   private passages are blocked from hosted models (see the
   [security record](docs/security/2026-12-09-egress-guard.md)).
4. **Answering.** The model is instructed to answer only from the passages and to say so when
   they do not answer the question; it can still go beyond them, which is why answers are
   evaluated. Decoding settings are explicit (temperature 0, fixed seed).
5. **Citations.** OpsMind, not the model, attaches the citation: each sentence gets the
   passage that shares most of its content words. A citation shows where the wording comes
   from; it does not prove the reasoning is right.
6. **Sentence check.** A natural-language-inference model (DeBERTa-v3) checks each sentence
   against the passages. Its verdicts are recorded in every evaluation; its warnings are
   hidden from users for now because measurement showed most of them were false alarms.
7. **Answer cache.** Repeated questions with the same passages and settings are answered
   from a local SQLite cache.

## Results so far

All numbers below were measured on synthetic data: 6 policy documents and 61 questions
(37 development, 24 validation, 10 that must be refused). They describe this question set,
not real-world accuracy, and the validation questions were seen during development.

### Answer accuracy

Questions passed (right behaviour, every required fact, no forbidden claim), scored with the
stricter evaluator version 2:

| Answer model | Where it runs | Passed | Time per answer |
| --- | --- | --- | --- |
| qwen2.5:1.5b | Ollama, office CPU | 35–37 / 61 | ~3–4 s |
| qwen2.5:3b | Ollama, office CPU | 51–52 / 61 | ~12–14 s |
| qwen/qwen3.8-27b | Groq (hosted) | **58 / 61** | ~1–3 s |

Three failures observed in the 27B runs: one question needs a superseded document version that is
not searched (by design), one is a retrieval miss (the gifts section is not found), and one is
a two-policy question the model refuses although both passages are present.

### What the audit changed

A self-audit before the next feature (December 2026) found that the original grader passed
some wrong answers. A stricter evaluator was written, with regression tests proving that
content-free answers, flipped yes/no answers and other questions' answers fail. Re-scoring
every saved run showed the old grader inflated scores by at most one question per run, so
the model comparison above holds.

### The sentence check, measured

150 answer sentences were labelled by hand, without seeing the check's verdicts:

| Measure | Result |
| --- | --- |
| Problem sentences the check caught (recall) | 25–42 % (depending on the label definition) |
| Fine sentences it flagged anyway (false-positive rate) | about 16 % |
| Its warnings that were right (precision) | 25–43 % |

Conclusion: the check recognises when a sentence repeats a passage, not whether its
reasoning is right, so its warnings are off by default. Choosing citations by word overlap
instead of by the check raised correct citations from 107 to 124 of 131 supported sentences,
with no wrong ones.

## What has been built

- **Ingestion**: plain-text documents with validated metadata; section chunking with exact
  offsets and stable IDs; version status (current / superseded); classification per chunk.
- **Retrieval**: pinned embedding model, persistent ChromaDB index with an index format
  version and model check; in-memory reference store for tests.
- **Generation**: Ollama and OpenAI-compatible backends with explicit decoding, retries with
  back-off, clear errors; streaming; answer cache; refusal detection.
- **Security**: two-layer egress guard for hosted and remote models, fail-closed for
  unclassified documents, tested against the actual request payload.
- **Evaluation**: `opsmind eval` with versioned question sets, reference evidence per
  question, required and forbidden facts, retrieval metrics (first, any, all needed
  sections), re-scoring of saved runs (`opsmind rescore`), and a full provenance record per
  run (commit, uncommitted diff, evaluator version, index fingerprint, prompt, model digest,
  settings without secrets, library versions).
- **Measurement tools**: a hand-labelling page and scoring scripts for the sentence check
  (confusion matrix, 95 % intervals, agreement between labellers); oracle experiments that
  separate retrieval errors from model errors.
- **Engineering**: Ruff linting and formatting and 362 fast tests, run by a GitHub Actions
  workflow on every push; integration tests with the real models run locally; exact
  dependency versions in `constraints.txt`; a decision record for every significant change.

## Quick start

Requires Python 3.12 (Windows commands shown; Linux and macOS work the same way).

```powershell
git clone https://github.com/dev-18-hackz/opsMind_AI.git opsmind-ai
cd opsmind-ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]" -c constraints.txt
copy .env.example .env

pytest                      # fast tests
opsmind index               # build the index from data/sample
opsmind search "How many annual leave days do I get?"
```

To get answers, either run [Ollama](https://ollama.com) locally (`ollama pull qwen2.5:3b`) or
set a hosted model in `.env`:

```text
OPSMIND_ANSWER_BACKEND=openai_compatible
OPSMIND_LLM_API_KEY=...          # .env only, never committed
```

Then:

```powershell
opsmind ask "Can I carry unused leave days into next year?"
opsmind chat                # several questions, models loaded once
opsmind eval                # score the whole question set
```

`constraints.txt` pins the exact library versions everything was measured with; `pytest`
fails if the installed versions differ.

## Configuration

All settings come from `OPSMIND_*` environment variables or `.env`; `.env.example` documents
each one. The most important:

| Setting | Default | Meaning |
| --- | --- | --- |
| `OPSMIND_DOCUMENTS_DIR` | `data/sample` | Documents to index |
| `OPSMIND_TOP_K` | `3` | Passages given to the model |
| `OPSMIND_ANSWER_BACKEND` | `ollama` | `ollama` or `openai_compatible` |
| `OPSMIND_OLLAMA_MODEL` | `qwen2.5:3b` | Local model |
| `OPSMIND_LLM_MODEL` | `qwen/qwen3.8-27b` | Hosted model |
| `OPSMIND_OUTSIDE_ALLOWED_CLASSIFICATIONS` | `["public", "synthetic"]` | What may go to a hosted model |
| `OPSMIND_SHOW_CHECK_WARNINGS` | `false` | Show the sentence check's warnings |
| `OPSMIND_ANSWER_CACHE` | `true` | Reuse answers to identical questions |

## Evaluation

```powershell
opsmind eval                          # all 61 questions
opsmind eval --split development      # tune on these only
opsmind rescore artifacts/evals/<run> # re-score saved answers with the current evaluator
```

Each run is saved under `artifacts/evals/<time>/` with every answer, its scores, the passages
retrieved and the provenance record. See [evals/README.md](evals/README.md) for the question
format, what each score means and the rules for changing questions.

## Project layout

```text
src/opsmind/
  config.py            settings
  security.py          egress guard
  ingestion/           loading and chunking
  retrieval/           embeddings, ChromaDB, search
  generation/          prompts, backends, citations, sentence check, cache
  evaluation/          question sets, scoring, runner, provenance, re-scoring, label scoring
  cli.py               the opsmind command
tests/                 fast and integration tests
data/sample/           six synthetic policy documents with metadata
evals/                 question set, archive, labelling set, analysis scripts
docs/                  audit and security decision records
constraints.txt        exact dependency versions
```

## Known limitations

- **Synthetic data only.** Six short, cleanly structured documents. Behaviour on real PDFs,
  tables and long sections is untested.
- **The validation questions have been seen.** They were read while developing, so they are
  a check of finished work, not an unseen test. An independently held-out test set is
  planned.
- **The sentence check is unreliable** (see above) and stays hidden until a better version
  measures well.
- **Hosted free tier.** Groq's free tier currently allows 100 requests a day for the 27B
  model, and its answers are not perfectly repeatable even at temperature 0.
- **Single-user command-line tool.** No API, access control or multi-user service yet.

## Future work

In the order planned:

1. **Oracle experiments** (in progress): give the model the correct passages to measure how
   much error comes from retrieval versus the model.
2. **An independently held-out test set**: new documents with sub-clauses, tables,
   amendments with effective dates and an embedded prompt-injection attempt, labelled with
   written definitions first and kept unseen during development and model selection.
3. **More reliable answer verification**: exact checks for numbers, durations and negation alongside the
   NLI model, judged on the labelled sentences.
4. **Retrieval**: hybrid keyword and vector search, a re-ranker, and version applicability
   by effective date.
5. **Robustness**: build a new index before replacing the old one; prompt-injection tests.
6. **Enterprise basics**: PDF and Word ingestion with page numbers, per-document access
   control, audit log, structured logging.
7. **Service**: FastAPI, a simple web interface, Docker and deployment.

## Documentation

- [Stage 1 audit](docs/audit/2026-12-09-stage1-audit.md): critical review before new features
- [Egress guard](docs/security/2026-12-09-egress-guard.md): security design and threat model
- [Stricter grading](docs/audit/2026-12-09-stricter-grading.md): evaluator version 2
- [Sentence check](docs/audit/2026-12-21-sentence-check.md): measurement and decisions
- [PROGRESS.md](PROGRESS.md): dated log of every change and measurement
- [evals/README.md](evals/README.md): evaluation format and rules

## Author

Tushar Mandal ([@dev-18-hackz](https://github.com/dev-18-hackz)).
