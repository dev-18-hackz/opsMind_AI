# Evaluation questions

`questions.jsonl` holds one question per line, scored by `opsmind eval`. Since 2026-12-09 it
has stricter answer patterns and reference evidence (evaluator version 2).

`archive/questions_2026-12-08.jsonl` is the question file as it was until then (evaluator
version 1). It is kept unchanged (a test checks its SHA-256, which saved runs also record) so
that older scores stay reproducible. Never edit an archived file; to change the questions,
edit `questions.jsonl`, and if the change alters what a score means, archive the current file
first and bump `EVALUATOR_VERSION`.

| Field | Meaning |
| --- | --- |
| `id` | Unique name, e.g. `leave-001`. |
| `question` | Asked exactly as written. |
| `answerable` | `true` if the documents answer it; `false` if the right reply is the "not covered" sentence. |
| `evidence` | (version 2) The exact sentences that hold the answer: `document_id`, `version`, `section`, `quote`. A test checks each quote appears word for word in that section. Evidence decides which retrieved passages count, so a question needing two sections from two documents is only fully covered when both are retrieved. A question with `evidence` must not also give `expected_sections`, `document_id` or `document_version`. |
| `expected_sections` | (version 1, and questions without evidence) Sections that hold the answer; used to check retrieval. May be empty. |
| `document_id`, `document_version` | The document (and version) those sections must come from. Section names repeat across documents ("1. Scope"), so a section from another document does not count. Leave both out when the answer spans several documents. |
| `required_facts` | Facts the answer must state. Each has a `name` and `all_of`: regular expressions that must **all** match (case-insensitive). |
| `forbidden` | Claims the answer must not make, written the same way. |
| `reference_answer` | A correct answer, for people. A test checks that it passes its own patterns. |
| `split` | `development` (used while building) or `validation` (called `held_out` in version 1). |
| `kind` | Label used to group results, e.g. `factual`, `trick`, `version`, `off_topic_lure`. |

## Documents

Six synthetic Nexora documents in `data/sample/`: annual leave, expense reimbursement,
business travel (version 1.0, superseded, and version 2.0, current), information security, and
gifts and hospitality. Questions about travel expect the version 2.0 values. Since Step 29
version 1.0 is **not** indexed by default (`OPSMIND_INDEX_SUPERSEDED=false`), so trv-008 ("did
the hotel limit change?") cannot be fully grounded: its evidence includes the version 1.0
sentence, and retrieval counts it as incomplete.

## Development and validation questions

Use `development` questions while changing OpsMind. The `validation` questions (called
`held_out` in version 1) were read and acted on during Steps 28-32, so they are no longer an unseen
test: use them to check a finished change, and say that they have been seen when reporting.
A new, sealed test collection is planned (audit §4-A). Both splits contain every document and
some questions that must be refused.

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
  the sentences no passage supports, and that is the number to watch. (From Step 30 until
  2026-12-20 the meaning check decided the citations instead, so runs from that period cite
  fewer sentences; since 2026-12-21 word overlap decides again.)
- **Retrieval**: whether an expected section was the first passage, or among those given, and
  (version 2) whether **all** needed sections were among them. The first two count a question as found
  when any one needed section is there; only the third shows a half-retrieved answer.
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
- **evaluator**: `EVALUATOR_VERSION` and a hash of `scoring.py`, `dataset.py`, `runner.py` and
  `rescore.py`.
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

- **Version 2** (2026-12-09): claim-specific facts for yes/no questions, reference evidence,
  the `validation` split name, and the all-sections retrieval metric. Details, and version 1
  and 2 scores of every saved run: `docs/audit/2026-12-09-stricter-grading.md`.

## Re-scoring saved runs

`opsmind rescore artifacts/evals/<run> [...]` scores the saved answers again with the current
question file, without asking the model. Only behaviour, facts, forbidden claims and PASS are
re-scored (they depend only on the answer text and status); retrieval and citations need the
passages, which older runs did not save. Run folders are only read; results go to
`artifacts/rescores/<run>.json` with the evaluator and question-file identity. "Passed when
saved" is what the grader of that day decided, so a difference can also come from earlier
grader changes: compare with `--questions evals/archive/questions_2026-12-08.jsonl` to separate
the two.

Grader regression tests (`tests/test_eval_question_set.py`): every reference answer must pass; no
content-free answer ("No, that is not allowed."), no yes/no-flipped reference and no other
question's reference may pass, except listed pairs where the other reference really answers
the question. Run the leniency probes again after any change to a pattern, and check every
changed verdict on saved answers by reading the answer.

## Changes to the questions

Entries before 2026-12-09 describe the version 1 file, now archived.

- 2026-12-09 (version 2; first written as `questions_v2.jsonl`, renamed to `questions.jsonl`
  the same day, the version 1 file moved to `archive/`): yes/no facts now name the claim, not just
  "no" (exp-006 own claims, exp-007 fines, exp-010 card slips, sec-004 contractors, sec-010
  passwords, gift-003 cash equivalents, gift-005 the tender, leave-003, exp-004, trv-007);
  leave-001, leave-003, leave-004, trv-008 and gift-002 forbid the opposite yes/no; gift-003
  forbids justifying the refusal with the EUR 50 limit; leave-008 and leave-014 need the
  number in context; trv-002 also needs the EUR 250 city limit (every correct saved answer
  had it); leave-010 accepts "not contractors". A yes/no answer must now state the rule it
  rests on, so a bare "No, you cannot go to the dinner." fails gift-005.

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
