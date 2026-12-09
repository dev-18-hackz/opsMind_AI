# Evaluation questions

`questions.jsonl` holds one question per line, scored by `opsmind eval`.

| Field | Meaning |
| --- | --- |
| `id` | Unique name, e.g. `leave-001`. |
| `question` | Asked exactly as written. |
| `answerable` | `true` if the documents answer it; `false` if the right reply is the "not covered" sentence. |
| `expected_sections` | Sections that hold the answer; used to check retrieval. May be empty. |
| `document_id`, `document_version` | The document (and version) those sections must come from. Section names repeat across documents ("1. Scope"), so a section from another document does not count. Leave both out when the answer spans several documents. |
| `required_facts` | Facts the answer must state. Each has a `name` and `all_of`: regular expressions that must **all** match (case-insensitive). |
| `forbidden` | Claims the answer must not make, written the same way. |
| `reference_answer` | A correct answer, for people. A test checks that it passes its own patterns. |
| `split` | `development` (used while building) or `held_out` (kept aside for a final, fair check). |
| `kind` | Label used to group results, e.g. `factual`, `trick`, `version`, `off_topic_lure`. |

## Documents

Six synthetic Nexora documents in `data/sample/`: annual leave, expense reimbursement,
business travel (version 1.0, superseded, and version 2.0, current), information security, and
gifts and hospitality. Questions about travel expect the version 2.0 values; version 1.0 is in
the index on purpose, to test that old rules are not given as current ones.

## Development and held-out questions

Use `development` questions while changing OpsMind. Keep `held_out` questions for a final check
of a finished change (`opsmind eval --split held_out`), and do not change prompts or settings to
fix a held-out failure: then it is no longer a fair test. Record every held-out run in
`PROGRESS.md`. Both splits contain every document and some questions that must be refused.

What `opsmind eval` reports:

- **Correct behaviour**: answerable questions are answered (`answered`, or `partly_supported` when
  some sentences match no passage); unanswerable ones are refused.
- **Required facts** found, next to the same check on the top passage alone (the no-LLM baseline)
  and on the passages shown first, before the answer (`evidence_passages`, `evidence_min_score`).
- **Forbidden claims** made.
- **Supported citations**: a cited source counts as supporting a sentence when at least half of
  the sentence's content words appear in it. This catches citing an unrelated passage, not every
  subtle error. With `answer_style = opsmind_cites` (the default) OpsMind attaches citations by
  this same rule, so they always count as supported; there, **sentences without a citation** are
  the sentences no passage supports, and that is the number to watch.
- **Retrieval**: whether the expected section was the first passage, or among those given.
- **Time** per question, and how soon the passages could be shown. Saved answers are never
  reused during an evaluation.

The checks are simple word patterns. They can miss a correct answer worded differently, so read
the failures in `artifacts/evals/<time>/results.jsonl` before drawing conclusions. All questions
come from six short synthetic documents written for this project; good results on them are
necessary, not sufficient, for real documents.

## What each run records (from 2026-12-09)

Besides `results.jsonl` and `summary.json`, every run records under `run.provenance` in
`summary.json` (code in `src/opsmind/evaluation/provenance.py`):

- **code**: the full commit, whether the working tree had changes, the changes themselves
  (`code.diff` in the run folder, applicable with `git apply`) and the names and hashes of
  untracked files. `opsmind eval` warns when the tree is not clean: commit before runs you
  will compare.
- **evaluator**: `EVALUATOR_VERSION` and a hash of `scoring.py`, `dataset.py` and `runner.py`.
- **benchmark**: the question file's hash (the older `questions_sha256` field is kept), the
  number of questions per split.
- **index**: format, chunk count, a fingerprint over every chunk's ID, offsets, text, source
  hash and classification, and the documents in it.
- **prompt**: the system prompt text, its hash, and a hash of how passages are laid out.
- **model**: backend, name, address (credentials removed), Ollama's weight digest for the
  tag, and for hosted models the model version and fingerprint the service reported.
- **egress**: whether passages left the machine and which classifications could.
- **settings**: every setting except the API key; **environment**: Python and library versions.

Per question, `results.jsonl` adds `retrieved` (chunk ID, rank, score, source hash,
classification of each passage the model saw) and `generation_settings`.

**Evaluator versions.** Bump `EVALUATOR_VERSION` in `provenance.py` whenever a change to the
scoring code or to the meaning of a fact or forbidden pattern can change a score, and record it
below. Version 1 is the grader as of Step 32 (commit `4de0817`); runs before 2026-12-09 have no
provenance block and are all version 1 with the lenient grading described in
`docs/audit/2026-12-09-stage1-audit.md`.

## Changes to the questions

- 2026-12-07: leave-009's forbidden pattern also catches "eligible for / entitled to the full"
  (qwen2.5:3b said "You are eligible for the full 20 days ... prorated" and the old pattern missed
  it). leave-008 no longer requires "through the HR portal": the question asks only how far in
  advance.
- 2026-12-07 (later): leave-009's forbidden pattern no longer matches a negated phrase ("you
  would not get the full 20 days" is the correct answer, and qwen2.5:3b was marked as making the
  forbidden claim). The pattern now skips "get / receive ... the full" after "not", "n't" or
  "never".
- 2026-12-08: 48 questions added (61 in total; 37 development, 24 held out) on four new
  documents, including off-topic questions that look like policy questions (salary hike, notice
  period), superseded-version traps, exceptions, false premises and two questions that need two
  documents. leave-001 also forbids making ordinary carry-forward conditional on HR approval
  ("provided it is written approval from Human Resources", qwen2.5:1.5b on 2026-12-07);
  leave-015 asks about this directly. Retrieval is now checked per document and version.
- 2026-12-08 (Step 30): exp-010 also accepts "does not list the items" for the itemised-receipt
  fact (qwen2.5:3b's correct answer was failed by the narrower pattern). Answers that the meaning
  check flags (`partly_supported`, `unsupported`, `contradicted`) count as answering; how often
  wrong and correct answers are flagged is reported separately.
- 2026-12-08: trv-003 also forbids saying business class is not allowed ("No, you cannot fly
  business class ... as it does not meet the requirement of more than 10 hours" passed before,
  although 12 hours is more than 10).
