# Stricter grading: evaluator version 2 (audit F1, F8; reference evidence for §4-D)

Names used here: **version 1** is the grader and question file as of Step 32 (now
`evals/archive/questions_2026-12-08.jsonl`); **version 2** is the stricter grading from this
change (`evals/questions.jsonl`). **Reference evidence** is the exact policy sentences a
correct answer rests on (often called "gold" evidence in evaluation work). Tables and short
notes abbreviate the versions as v1 and v2.

File names: written first as `evals/questions_v2.jsonl`, `tests/test_eval_gold_v2.py`,
`tests/test_eval_v2_scoring.py` and `docs/audit/2026-12-09-evaluator-v2.md`; renamed the same
day to the names used below. File contents and fingerprints did not change in the rename.

Date: 2026-12-09. Status: implemented and measured in the sandbox on copies of the PC's saved
runs; **verified on the PC** the same day: Ruff clean, 346 and 9 tests passed, and
`opsmind rescore` printed exactly the figures in section 4.

Product code is unchanged: only `src/opsmind/evaluation/`, the `rescore` command, the question
files, tests and documentation changed. The version 1 question file is archived unchanged, and every saved run is unchanged.

## 1. What was wrong (from the Stage 1 audit)

F1: the v1 grader passed wrong answers. Many yes/no facts were just `\bno\b|\bnot\b|…`, and many
forbidden claims only `^\W*yes\b`. Measured on the 51 answerable questions with
`evals/analysis/grader_leniency.py`: a content-free "No, that is not allowed." / "Yes, that is
allowed." passed 6; another question's reference answer passed 17; a reference with Yes/No
flipped passed 5.

F8: retrieval counted a question as found when *any* expected section was retrieved, and a
question without a document (cross-001) accepted "1. Scope" from any document.

## 2. Design, and what I rejected

| Option | Verdict |
| --- | --- |
| Edit the question file and keep no copy | Rejected. Saved runs record the file's hash; version 1 numbers must stay reproducible. |
| **Archive the version 1 file unchanged (hash test), new patterns in `questions.jsonl`** | Chosen. Same 61 questions, same IDs and wording. |
| LLM judge | Rejected for now: a second model with its own errors and cost. Useful later as a second opinion, never as the only grader. |
| Human grading of every answer | Most accurate, does not scale; right for the claim-level set (§4-E), not for every run. |
| Make patterns stricter everywhere | Rejected. Stricter regexes also reject correct paraphrases. Each change was limited to a probe that showed a fault, and checked against every saved answer. |

Rules applied to the answer patterns:

1. A yes/no fact names the claim ("fines are not reimbursed", "gift cards are cash
   equivalents"), not just a negation word.
2. Where the reference starts with Yes or No, the opposite word at the start is forbidden.
3. A yes/no answer must state the rule it rests on. Consequence, chosen deliberately: "No, you
   cannot go to the dinner." no longer passes gift-005 (it gives no reason; a guess looks the
   same).
4. Each answerable question lists its reference **evidence**: exact sentences with document,
   version and section. A test checks every quote appears word for word in that section of the
   sample documents. Evidence also decides which retrieved passages count.
5. `held_out` is renamed `validation` in v2: those questions were read and acted on during
   Steps 28-32 (audit §4-A), so they are a check of finished work, not an unseen test.

## 3. Grader regression tests (measured)

`tests/test_eval_question_set.py`, 16 tests:

| Probe on the 51 answerable questions | v1 | v2 |
| --- | --- | --- |
| Content-free answer passes ("No, that is not allowed." etc.; v2 also "Yes." and "No.") | 6 | **0** |
| Yes/No-flipped reference passes | 5 | **0** |
| Another question's reference passes | 17 questions | **10 pairs, all read and listed as genuinely correct** |
| Own reference passes | 51 | 51 |

The 10 remaining cross-passes are not grader faults: the other reference really answers the
question (e.g. exp-003 and trv-010 ask the same thing; leave-016's reference states leave-008's
5-working-day rule). The test fails if any other pair passes, or if a listed pair stops passing.

Mutation check: I weakened the grader five ways (removed gift-003's new forbidden claim;
removed "password" from sec-010; corrupted one evidence quote; made retrieval ignore the
evidence document; made "all sections" count any section). Each made at least one test fail;
the unmodified copy passed.

## 4. Effect on real answers (measured, sandbox, copies of the PC's 25 saved runs)

Every changed verdict across the 273 distinct saved answers to the current questions, version 1
patterns versus version 2 patterns:

| Question | Answer (abridged) | v1 | v2 | Reading |
| --- | --- | --- | --- | --- |
| gift-003 (7 runs, qwen2.5:3b) | "No … the maximum value … is EUR 50 … A gift card valued at EUR 20 is within this limit …" | PASS | FAIL | Correct verdict, wrong rule: gift cards are never allowed. The audit's known false PASS. |
| gift-005 (2 runs, qwen2.5:1.5b) | "No, you cannot go to the dinner." | PASS | FAIL | Correct verdict, no reason given; rule 3 above. |

No answer went from FAIL to PASS. One false FAIL found during drafting (leave-010, "…not
contractors.") was fixed before the numbers below; it is now a test.

`opsmind rescore` on every saved 61-question run (PASS out of 61):

| Run | Model | Saved (grader of the day) | Version 1 now | Version 2 | V2 development | V2 validation |
| --- | --- | --- | --- | --- | --- | --- |
| 20261208T142409Z | qwen2.5:1.5b | 36 | 37 | 37 | 25/37 | 12/24 |
| 20261208T143102Z | qwen2.5:1.5b | 35 | 37 | 36 | 24/37 | 12/24 |
| 20261208T143537Z | qwen2.5:1.5b | 34 | 36 | 35 | 23/37 | 12/24 |
| 20261208T145442Z | qwen2.5:3b | 45 | 47 | 47 | 33/37 | 14/24 |
| 20261208T152225Z | qwen2.5:3b | 46 | 48 | 48 | 34/37 | 14/24 |
| 20261208T160115Z | qwen2.5:3b | 49 | 53 | 52 | 35/37 | 17/24 |
| 20261208T161628Z | qwen2.5:3b | 48 | 52 | 51 | 35/37 | 16/24 |
| 20261208T162650Z | qwen2.5:3b | 48 | 52 | 51 | 35/37 | 16/24 |
| 20261208T171424Z | qwen2.5:3b | 49 | 53 | 52 | 35/37 | 17/24 |
| 20261208T180019Z | qwen2.5:3b | 49 | 53 | 52 | 35/37 | 17/24 |
| 20261208T194127Z | qwen2.5:3b | 53 | 53 | 52 | 35/37 | 17/24 |
| 20261208T195521Z | qwen2.5:3b | 52 | 52 | 51 | 35/37 | 16/24 |
| 20261208T221933Z | qwen/qwen3.8-27b (Groq) | 58 | 58 | **58** | 37/37 | 21/24 |
| 20261208T222240Z | qwen/qwen3.8-27b (Groq) | 58 | 58 | **58** | 37/37 | 21/24 |

"Saved" versus "Version 1 now" differ for runs before Step 30/31 because the grader changed
then (already recorded in PROGRESS.md); "Version 1 now" versus "Version 2" is the effect of this change.

What this shows:

- The v1 leniency was real in the probes but cost little on real answers: at most **1** false
  PASS per run. The historical figures were upper bounds, but close ones.
- The 3B → 27B difference holds under v2: 51-52 versus 58 of 61.
- What it does not show: v2 is still a set of word patterns. It rejects the wrong answers it was
  built to recognise. A wrong answer phrased in a way no pattern anticipates can still pass.
  Only independent human labels (§4-E) can estimate that rate.

## 5. Retrieval with reference evidence (measured, sandbox, current index without version 1.0)

| | Development (33) | Validation (21) |
| --- | --- | --- |
| Right passage first | 32 | 16 |
| Any needed passage in top 3 | 33 | 20 |
| **All** needed passages in top 3, v1 sections | 33 | 19 |
| **All** needed passages in top 3, v2 evidence | 33 | **17** |

Incomplete in v2: gift-002 and gift-006 (section 2 "Accepting gifts" not retrieved),
cross-001 (security policy scope not retrieved; v1 accepted any "1. Scope"), trv-008 (needs
travel version 1.0, which is not indexed by default; by design, see `evals/README.md`).
`opsmind eval` now reports this as "all needed sections".

## 6. Files

New: `evals/archive/questions_2026-12-08.jsonl` (the version 1 file, moved unchanged),
`src/opsmind/evaluation/rescore.py`, `tests/test_eval_question_set.py` (16),
`tests/test_eval_evidence_and_rescore.py` (13), this document.
Changed: `evaluation/dataset.py` (evidence, `validation` split), `evaluation/scoring.py`
(`score_text`, needed passages found/total), `evaluation/runner.py` (`retrieval_all_at_k`),
`evaluation/provenance.py` (`EVALUATOR_VERSION = "2"`, rescore.py hashed), `cli.py` (`--split` choices, `rescore` command, summary line),
`tests/test_eval_provenance.py` (file list), `evals/README.md`.
`evals/questions.jsonl` now holds the version 2 patterns. The audit's scripts in
`evals/analysis/` read the archived file (path changed only). Every saved run is unchanged.

Results in the sandbox: Ruff clean; `pytest` 346 passed; `pytest -m integration` 9 passed.

## 7. Open

- The 10 listed cross-pass pairs and the gift-005 decision are my reading; please check them.
- F2 (the "flagged" metric is not a false-alarm rate) is unchanged; it needs the claim-level
  labels of §4-E.
- Saved runs before 2026-12-09 cannot be re-scored for retrieval or citations (passages not
  saved).

## 8. To confirm on the PC

```powershell
ruff check . ; ruff format --check . ; pytest ; pytest -m integration
opsmind rescore (Get-ChildItem artifacts\evals -Directory -Filter 20261208T* | ForEach-Object FullName)
```

Expected: 346 and 9 passed; the rescore table in section 4.
