# Progress

What changed and what was verified, newest first. Each entry records only
results confirmed by command output.

## 2026-12-21 — Oracle experiments prepared (audit §4-D); first runs on the PC

First PC runs (Tushar's output, Groq qwen/qwen3.8-27b, condition `retrieved`):

- Run 1: 58/61 (trv-008, gift-006, cross-001 failed, as on 2026-12-08), but the script
  crashed while saving (`code.diff` is bytes; my bug, missed because the sandbox smoke test
  ran outside a git repository). Fixed and re-tested inside a repository with uncommitted
  changes.
- Run 2 (`artifacts/oracle/20261221T172402Z`): 42/61 because 17 questions hit Groq's limit:
  this model now allows **100 requests per day** (HTTP 429 "requests per day (RPD): Limit
  100"), not about 1,000 as noted on 2026-12-08. The run took 1 h 48 min of retries.
- Run 2 also refused exp-008 although the right passage was first ("The provided policy
  documents do not answer this question."); it passed in run 1 and both 2026-12-08 runs with
  the same passages. So Groq answers are not fully repeatable despite temperature 0 and
  seed 0: differences of one or two questions between conditions are noise.
- Changed: `oracle_eval.py --ids` (run only named questions) and `--changed-only` (skip
  questions whose passages equal `retrieved`; in the sandbox only 4 questions differ for
  `retrieved_plus`); `oracle_compare.py` merges partial runs and compares all conditions on
  the same questions.


- `evals/analysis/oracle_eval.py CONDITION`: runs the question set with the configured answer
  model, changing only the passages given: `retrieved` (normal), `oracle` (exactly the
  reference-evidence passages; off-topic questions keep the retrieved ones) or
  `retrieved_plus` (retrieved, plus any missing reference passage at the end). Reference
  passages come from `data/sample` with the index's loader and chunker, so travel 1.0
  (trv-008) is available; the egress guard still checks every passage; no answer cache.
  Saved like an eval run (with provenance) under `artifacts/oracle/`.
- `evals/analysis/oracle_compare.py RUN...`: PASS per condition and split, and the questions
  whose result changes.
- Sandbox smoke test with a fake model that echoes the passages it got: trv-003 oracle =
  Flights only; trv-008 oracle = hotels v1.0 and v2.0; retrieved_plus = the 3 retrieved
  plus travel 1.0 hotels. `ruff` clean, `pytest` 362 passed.

## 2026-12-21 — Answer model Groq on the PC; citations back to word overlap

- Tushar switched the PC to Groq (`OPSMIND_ANSWER_BACKEND=openai_compatible` in `.env`).
  Seen on the PC: start-up line "0 indexed passage(s) are not cleared"; a repeated question
  came from the answer cache (0.19 s); trv-003 answered correctly in 0.7 s.
- That answer showed a citation problem: the main sentence uncited, the approval sentence
  cited to the travel-approval passage instead of flights. Citations came only from the
  meaning check (confirmed sentences, best entailment).
- Measured on the 150 labelled sentences against reference evidence: of 131 backed
  sentences, the old rule cited the right passage for 107, a wrong one for 4, none for 20;
  word overlap (at least half the content words) for 124, 0 and 7. Better on both splits.
  Cost: 15 instead of 11 of the 19 unbacked sentences get a citation.
- Changed: `cite_by_opsmind` cites by word overlap; the check still sets the status and the
  not-confirmed list. Sandbox: `ruff` clean, `pytest` 362 passed (2 tests rewritten for the
  new rule), `pytest -m integration` 9 passed. Details in
  `docs/audit/2026-12-21-sentence-check.md`.
- Verified on the PC (Tushar's output): `ruff` clean, `pytest` 362 passed, `pytest -m
  integration` 9 passed; trv-003 re-asked: both sentences now cite [S1] (Flights). Commit
  `6e91324`, pushed.

## 2026-12-21 — Sentence-check warnings off by default; two cheap fixes tested and rejected

Record: `docs/audit/2026-12-21-sentence-check.md`. Sandbox: `ruff` clean, `pytest` 362
passed (4 new), `pytest -m integration` 9 passed.

Verified on the PC (Tushar's output, 2026-12-21): `ruff` clean, `pytest` 362 passed,
`pytest -m integration` 9 passed, `pytest -m hosted` 1 passed (Groq key and model work);
`opsmind ask` shows the neutral status line and no warnings. Commit `c9c1d6c`, pushed.
Both asks ran on qwen2.5:1.5b (Ollama), as `.env` still selects; the first took 81.7 s
(model load 38.9 s, cold), the second 3.5 s.

- New setting `OPSMIND_SHOW_CHECK_WARNINGS`, default false: `ask` and `chat` hide the
  "! Not confirmed" / "!! Contradicts" lines and show one neutral status for checked answers
  (no "every sentence is confirmed" either). The check still runs and evals still record it.
- Tested on the 150 labelled sentences, chosen on development (89), checked on validation
  (61); the recomputed check reproduces all 150 logged verdicts. Only the most similar
  passage may contradict: same warnings, and on development it demoted the one real
  "contradicts". Sentence plus a neighbouring sentence: development warnings 17 -> 13, still
  only 2 right (Claude's labels); validation 11 -> 9, one real warning lost. Neither adopted.
- What the check gets wrong: false alarms are mostly rules applied to the asker's facts and
  negation/paraphrase; misses are wrong reasoning in the passage's own words (the gift card
  "because the maximum is EUR 50" is confirmed and cited). Open: citations on such sentences.
- Scripts: `evals/analysis/check_variants_pairs.py`, `check_variants_compare.py`.

## 2026-12-11 — Meaning check measured against hand labels (audit §4-E)

Tushar's decision: his first labels are final. He judged "true" as "true and right for
this question", so his labels and Claude's measure different things; both are reported,
not merged. Two of his labels were corrected after he agreed they misread the policy
(gift-003 gift cards are banned whatever their value; leave-015 HR approval only for
exceptions). Agreement stays low (kappa 0.35 true, 0.22 backed; 51 of 150 differ).

The check's flag = "not confirmed" or "contradicted"; 28 of 150 sentences were flagged.

| Labels | Problem sentences caught | Fine sentences flagged | Flags that were right |
| --- | --- | --- | --- |
| Tushar, "true and right for this question" | 12 of 48 (25%, 95% CI 15-39%) | 16 of 100 (16%, 10-24%) | 12 of 28 (43%) |
| Claude, "true as a statement" | 7 of 20 (35%, 18-57%) | 21 of 130 (16%, 11-23%) | 7 of 28 (25%) |
| Claude, "backed by the passages shown" | 8 of 19 (42%, 23-64%) | 20 of 131 (15%, 10-22%) | 8 of 28 (29%) |

- Under every definition the check misses most problem sentences and most of its flags are
  false alarms. "Contradicted" was said 8 times; right 3-4 times.
- 27B: by Claude's labels 4 sentences were wrong and the check caught 1, while flagging 12
  fine ones. 3B: caught 6 of 16, flagged 9 fine ones.
- Tushar's "backed" labels were yes for 146 of 150 and are not used for conclusions.
- Lesson for the sealed test collection: write the label definitions with worked examples
  and have both labellers try 10 shared items before labelling the rest.

## 2026-12-11 — First labels for the meaning check: low agreement, definitions to settle

Tushar labelled all 150 sentences in the labelling page (2026-12-09 and 2026-12-11), saved as
`evals/labelling/labels_tushar.csv`. Claude labelled them separately afterwards
(`labels_claude.csv`), without looking at Tushar's labels or at the check's verdicts for
these items; Claude had read the audit, which discusses about a dozen of them.

- Agreement is low: the labels differ on 53 of 150 sentences; Cohen's kappa 0.34 for
  "correct", 0.22 for "grounded".
- Main cause is the definitions, not the facts. Tushar marked true sentences that do not
  answer the question on their own as partly or no (25 partly vs yes, e.g. "Do not
  investigate the incident yourself."; verbatim policy sentences such as "Any exception
  requires written approval from Human Resources." as no). "Grounded" was yes for 146 of 150,
  including sentences that contradict the passage shown (sec-004 "does not apply to
  contractors"), so it was probably read as "the passages are about this".
- One policy misreading: gift-003, note "EUR 20 is less than EUR 50, so it should be
  acceptable"; the policy bans gift cards whatever their value, so the correct refusal was
  labelled no.
- Not yet a measurement. Claude's labels alone (one labeller, not adjudicated): the check
  flags 8 of 19 sentences not fully grounded (recall 0.42, 95% interval 0.23-0.64) and 20 of
  131 grounded ones (false-positive rate 0.15, 0.10-0.22); "contradicted" is right 3 of 8
  times against "correct".
- Next: agree the definitions, then settle the 53 disagreements; only then report the
  confusion matrix.

## 2026-12-09 — Hand labels for the meaning check: set and tool ready (audit §4-E)

Sandbox only; labelling not started. Nothing in the product changed.

- `evals/labelling/sentences_2026-12-09.jsonl`: the 150 distinct sentences the meaning check
  judged in the four Step 30/32 runs (3B and 27B), each with question, whole answer and the
  3 passages the model was given (retrieval re-run, as in the audit). Verdicts, scores,
  citations (OpsMind cites only confirmed sentences), run and model are left out.
  89 sentences from development questions, 61 from validation. The check flagged 28 of the
  150 (20 not confirmed, 8 contradicted).
- Labels per sentence: correct and grounded, each yes / partly / no / unsure.
- `src/opsmind/evaluation/label_scoring.py` (confusion matrix, rates with 95% Wilson
  intervals, Cohen's kappa) and `evals/labelling/score_labels.py` (looks verdicts up in the
  runs; per split and per model). `tests/test_label_scoring.py`: 12 tests.
- Labelling page (claude.ai artifact "OpsMind sentence labelling", private to Tushar): one
  sentence at a time, keys 1-4 / Q-R, saves to the page's database so Claude can read the
  labels, Copy-as-CSV as a fallback.
- Sandbox: `ruff` clean, `pytest` 358 passed.

## 2026-12-09 — Pushed; plain file names for the stricter grading

- Pushed provenance, lock file and evaluator version 2 (merge commit `5528d34`). The push was
  first rejected: commit `00cfc03` on GitHub had deleted `CLAUDE.md`. Tushar's decision:
  `CLAUDE.md` stays off GitHub (it lists PC names, paths and hardware); it is now in
  `.gitignore` and kept on the PC and in the claude.ai project. Earlier commits still contain
  it. CI result for this push: not yet seen.
- Renamed for clarity (contents and fingerprints unchanged): `evals/questions_v2.jsonl` ->
  `evals/questions.jsonl`; the old `evals/questions.jsonl` -> `evals/archive/
  questions_2026-12-08.jsonl` (sha `c1109cec...`, the file every earlier run used);
  `tests/test_eval_gold_v2.py` -> `tests/test_eval_question_set.py`;
  `tests/test_eval_v2_scoring.py` -> `tests/test_eval_evidence_and_rescore.py`;
  `docs/audit/2026-12-09-evaluator-v2.md` -> `docs/audit/2026-12-09-stricter-grading.md`.
  "Gold" is now "reference" in code and docs. `opsmind eval` and `rescore` default to
  `evals/questions.jsonl` again. The audit scripts in `evals/analysis/` read the archived file
  (path only; `grader_leniency.py` still gives 17 / 5 / 6 on it).
- Sandbox: `ruff` clean, `pytest` 346 passed, `pytest -m integration` 9 passed.

## 2026-12-09 — Evaluator v2: stricter gold, evidence spans, re-scoring (audit F1, F8)

Product code unchanged. Decision record and full tables:
`docs/audit/2026-12-09-evaluator-v2.md`.

Verified on the temporary office PC (Tushar's output, 2026-12-09): `ruff` clean (62 files),
`pytest` 346 passed (including `test_environment.py`, so the installed packages match
`constraints.txt`), `pytest -m integration` 9 passed. `opsmind rescore` on the fourteen
61-question runs of 2026-12-08 gave exactly the sandbox figures (1.5B 37/36/35, 3B 47-52,
27B 58 and 58; gift-003 PASS -> FAIL in the seven Step 29-30 3B runs).

- New `evals/questions_v2.jsonl` (same 61 questions); `evals/questions.jsonl` is frozen
  (a test checks its hash `c1109cec...`). `opsmind eval` now uses v2; `EVALUATOR_VERSION` "2".
- Yes/no facts name the claim; opposite Yes/No forbidden where the reference starts with one;
  gift-003 forbids justifying the refusal with the EUR 50 limit; trv-002 also needs EUR 250.
- Gold evidence: exact quotes with document, version and section for every answerable
  question; a test finds each quote in the sample documents. `held_out` is called
  `validation` in v2 (those questions were seen during Steps 28-32).
- Leniency probes on 51 answerable questions, v1 -> v2: content-free answers passing 6 -> 0;
  Yes/No-flipped references 5 -> 0; other questions' references 17 -> 10 pairs, each read
  and listed as genuinely correct. 16 grader regression tests; five deliberate weakenings of
  the grader each made a test fail.
- Changed verdicts on the 273 distinct saved answers: 2 answers, both PASS -> FAIL:
  gift-003 (qwen2.5:3b, 7 runs; the known wrong-rule answer) and gift-005 (qwen2.5:1.5b,
  2 runs; "No, you cannot go to the dinner." gives no reason). None FAIL -> PASS.
- New `opsmind rescore`: re-scores saved answers (text and status only) without the model;
  run folders are only read. v2 PASS of 61: qwen2.5:1.5b 35-37, qwen2.5:3b 47-52 (51-52 from
  Step 30 on), qwen3.8-27b 58 and 58 (unchanged). The v1 leniency cost at most 1 false PASS
  per run; the 3B-27B gap holds.
- New retrieval metric "all needed sections" (`retrieval_all_at_k`). Current index,
  validation: any needed passage 20/21, all 17/21 (v1 sections said 19): gift-002, gift-006,
  cross-001 half-retrieved; trv-008 needs travel v1.0, which is not indexed by default.
- Corrected `evals/README.md`: travel v1.0 is not indexed by default since Step 29 (F12).
- Sandbox (before the PC): `ruff` clean; `pytest` 346 passed (317 + 29); `pytest -m
  integration` 9 passed.
- Limits: v2 is still word patterns; it only rejects wrong answers it anticipates. The 10
  cross-pass pairs and the gift-005 rule are Claude's reading, to be checked by Tushar.

## 2026-12-09 — Dependency lock file (audit F7)

Sandbox first; on the PC `test_environment.py` passes (installed versions match the lock,
2026-12-09, evaluator-v2 check). CI with the lock: not yet seen (`ci.yml` edit by hand). `constraints.txt` pins the 106 packages
installed in the PC's `.venv` (read from its package folders; versions all measurements
used) plus `uvloop` for Linux only. Install with
`python -m pip install -e ".[dev]" -c constraints.txt` (README; header explains updates).

- Drift was real: the sandbox, installed from the same `pyproject.toml` earlier today, had
  16 packages at other versions (transformers 5.27.0 vs 5.26.0, regex, uvicorn,
  opentelemetry ...).
- A fresh Linux environment built only from the lock: all 105 applicable pins installed
  exactly; `ruff` clean; `pytest` 317 passed; `pytest -m integration` 9 passed.
- Found while testing the CI install: CPU-only torch from the PyTorch index cannot resolve
  the pinned dependencies there, and the next step then pulled CUDA torch plus 18 NVIDIA
  packages from PyPI. CI now installs torch from the CPU index with PyPI as an extra index,
  under the same constraints (gives `2.15.0+cpu`).
- `tests/test_environment.py` fails when installed versions differ from the lock (checked:
  fails in the old drifted sandbox environment, passes in the lock-built one).
  `opsmind eval` records the lock's hash and any differences in
  `run.provenance.environment.constraints` and prints a warning when they differ.
- `packaging` added to the dependencies (it was only installed indirectly).
- Limitations: pins are versions, not file hashes (no `--require-hashes`, which needs
  per-platform wheel hashes); the extra index on the torch step is limited to that step;
  `pip` itself is not pinned.

## 2026-12-09 — Evaluation runs record their full provenance (audit F6, F7 partly)

Sandbox: `ruff` clean (55 files), `pytest` 313 passed (293 + 20 new), `pytest -m
integration` 9 passed. Grader unchanged: `scoring.py`, `dataset.py` and
`evals/questions.jsonl` are byte-identical.

Verified on the temporary office PC (Tushar's output): `ruff` clean (57 files), `pytest`
313 passed, `pytest -m integration` 9 passed. First PC run failed one test of mine:
`write_text("\n")` writes "\r\n" on Windows, so the line-ending test doubled the "\r";
the test now writes bytes (the code under test was right). `opsmind eval --limit 3`
(run `20261209T160154Z`, qwen2.5:1.5b from `.env`) printed the uncommitted-changes warning
and saved `code.diff`; read back from the PC: commit `de461ed`, dirty, diff hash matches
the saved diff (9 changed files), the 2 new files listed as untracked with hashes; evaluator
v1; index format 3, 34 chunks, 5 documents, all synthetic; prompt hash equal to the old
field; Ollama digest `65ec0654...` for the tag; 24 settings recorded, no API key; per
question the 3 retrieved chunk IDs, ranks and scores. Result 1/3 passed (1.5B, 3 questions:
a plumbing check, not a measurement).

- New `evaluation/provenance.py`; `opsmind eval` now saves `run.provenance` in
  `summary.json`: full commit, dirty flag, `code.diff` (exact uncommitted changes) and
  untracked file hashes; `EVALUATOR_VERSION` ("1") plus a hash of the scoring code; benchmark
  hash and per-split counts; index fingerprint (chunk IDs, offsets, text, source hashes,
  classifications) and its documents; system prompt text and layout hash; Ollama weight
  digest, hosted served model and fingerprint; egress policy; every setting except the API
  key (credentials in URLs removed); Python and library versions.
- Per question in `results.jsonl`: `retrieved` (chunk ID, rank, score, source hash,
  classification) and `generation_settings`.
- Old fields are kept unchanged, so new runs stay comparable with historical ones.
- Bug found by the new tests and fixed: two runs finishing in the same second crashed at
  the end (`FileExistsError`) and lost the run's results; the second folder is now
  `<time>-2`.
- Checks: a temporary git repository proves a dirty tree is detected and that `code.diff`
  applies back to the exact code; two runs on identical inputs give identical provenance;
  editing a document or its classification changes the index fingerprint; API keys and URL
  passwords never reach the run folder (each of these tests fails when its fix is removed).
- Not done: a dependency lock file (F7) still needed; the environment record only shows what
  was installed.

## 2026-12-09 — Security fix: private passages never reach outside models (audit F4)

Design record: `docs/security/2026-12-09-egress-guard.md`. Sandbox: `ruff` clean,
`pytest` 293 passed (267 + 26 new), `pytest -m integration` 9 passed.

Verified on the temporary office PC (Tushar's output, 2026-12-09): `ruff check` clean,
`ruff format --check` 55 files, `pytest` 293 passed (26 in `test_egress_security.py`),
`pytest -m integration` 9 passed, `opsmind index` 34 sections from 5 documents (index
format 3, v1.0 left out), `pytest -m hosted` 1 passed (Groq reachable with the explicit
no-document guard; it sends one fixed sentence, so it confirms connectivity, not the
guard against document text).

- Root cause traced: `classification` was read into document metadata but dropped when
  chunks were built, so the index and the prompt had no idea what was private; the only
  guard checked the documents-folder setting. Also found: an `OPSMIND_OLLAMA_URL` on another
  host sent passages out with no check at all.
- Reproduced first: on the old code a test captured a request body to the hosted service
  containing a private passage.
- Fix: every chunk carries classification, source path and source SHA-256 (index format 3;
  older indexes are refused). Layer 1 (`ProvenancePolicy`, before the cache and the model)
  re-reads each retrieved passage's source file and refuses unless it is allowed and
  unchanged. Layer 2 (`PayloadGuard`, inside the hosted and remote-Ollama generators)
  blocks any request sharing 8+ words with an indexed passage that is not verifiably allowed;
  generators cannot be built without it. Default allowed: public, synthetic; internal and
  private only if listed in `OPSMIND_OUTSIDE_ALLOWED_CLASSIFICATIONS`; unclassified never.
- Mutation test: with both layers disabled 18 security tests fail (including the bypass);
  with one disabled only that layer's own tests fail.
- False refusals: 0 of 61 eval questions on the sample data (all synthetic). With one added
  private document sharing a scope sentence with the public policies: 4 of 61 refused
  (deliberate fail-closed; recorded as a limitation).
- End to end on the PC against Groq (`$env:OPSMIND_ANSWER_BACKEND="openai_compatible"`,
  `opsmind ask "How many annual leave days do employees receive?"`): start-up printed
  "0 indexed passage(s) are not cleared"; the synthetic passages were sent; answer "20 days
  ... [S1]", status `answered`, 7.1 s total, first words after 0.9 s. Not yet seen against
  the real service: a refusal (only tested with a mocked provider, by design: no private
  document should be indexed to try it).
- Noticed, not investigated (not security): the CLI shows "reading 0.0 s, writing 0.0 s"
  for Groq, and 7.1 s total against 0.9 s to first words in a single `ask`.
- Proposed, not implemented: reproducible eval run records (design record, section 8).

## 2026-12-09 — Stage 1 audit before Step 33 (no product code changed)

Tushar asked for a critical review before the next milestone. Full report:
`docs/audit/2026-12-09-stage1-audit.md`; reproduction scripts in
`evals/analysis/` (Ruff clean). Sandbox: `ruff` clean, `pytest` 267 passed,
`pytest -m integration` 9 passed (transformers resolved to 5.27.0 here vs
5.26.0 on the PC: no lock file).

Measured:

- Grader leniency (evals/questions.jsonl sha `c1109cec`): of 51 answerable
  questions, 6 pass with a content-free one-liner, 17 with another
  question's reference answer, 5 with the reference's Yes/No flipped. 3B
  gift-003 passed in both Step 30 runs with a false claim.
- NLI logs reproduce exactly (142/142 sentences). The 27B run's 13 flagged
  sentences: 6 NLI errors on the right passage, 2 contradictions raised by a
  passage not about the question, 1 sentence needing the next sentence,
  3 applying a rule to the asker's facts, 1 correct but ungrounded (gift-002:
  section 2 not retrieved), 0 fixable by combining retrieved passages
  (cause labels are Claude's and still need independent labelling).
  True and false contradictions share confidence (sec-004 0.977 vs
  leave-015 0.998), so no threshold separates them.
- Retrieval, held out: first 16/21, any needed section in top 3 20/21, all
  needed sections 19/21.
- Hosted-model guard bypass demonstrated with a temporary index.
- Cache: departments A (20 days) and B (25 days) sharing one cache file get
  their own answers; identical inputs share an answer with citations
  pointing to the current passages.
- Step 32 runs record git commit `24c1a29`, not `4de0817`: the trv-003
  grading fix was uncommitted at run time and the record does not show it.

Earlier conclusions withdrawn or weakened: recalibrating NLI thresholds for
27B; multi-passage NLI as the next step; "the 27B check gives more false
alarms than catches"; Step 31's "remaining failures are model reasoning".

## 2026-12-08 — Step 32 measured: qwen/qwen3.8-27b on Groq, two runs

Checks on the temporary PC: `pytest` 267 passed, `pytest -m hosted` 1
passed. Commit `4de0817` (includes the trv-003 grading fix), pushed.

| Run | Passed | Development | Held out | Behaviour | Facts | Forbidden | Flagged correct | Median time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261208T221933Z` | 58/61 | 37/37 | 21/24 | 58/61 (refused 10/10) | 78/83 | 0 | 11/48 | 1.96 s |
| `20261208T222240Z` | 58/61 | 37/37 | 21/24 | 58/61 (refused 10/10) | 78/83 | 0 | 11/48 | 2.77 s |

Compared with qwen2.5:3b on the same code (52-53/61, held out 16-17/24,
12-14 s): +5-6 questions, held out +4-5, no forbidden claim, about 5 times
faster (most remaining time is the meaning check on the PC). Answers were
the same in both runs. Same retrieval (48/54 first).

- Failures: trv-008 (by design, old version not searched); gift-006 (the
  gifts section is not retrieved; the model now refuses instead of
  inventing an answer from the meal limit); cross-001 (refuses a
  two-policy question although both scope passages are retrieved).
- New problem: the meaning check called 6 correct answers `contradicted`
  (leave-004 "public holidays are not deducted", trv-003 "12-hour flight is
  over the 10-hour rule", trv-009 "any rental car must be compact class"
  c=0.89, gift-007, leave-015 "you do not need HR approval" c=1.00,
  cross-002) and 5 more `partly_supported`/`unsupported`. The check was
  calibrated on 1.5B/3B answers, where its contradictions were mostly real
  (6 wrong, 2 correct); with this model wrong answers are rare, so its
  false alarms now dominate and "do not rely on this answer" would be shown
  on correct answers.

## 2026-12-08 — Step 32: hosted answer model through an OpenAI-compatible API (Groq)

Decision (Tushar): try a bigger model on Groq's free tier now; the laptop
GPU later. Synthetic documents only.

Done (written to the PC; sandbox: 267 fast tests pass; the real-service test
needs the key, which stays on the PC):

- `generation/openai_compatible.py`: `OpenAICompatibleGenerator` for any
  `POST /chat/completions` service. Explicit settings (temperature 0, seed 0,
  `max_completion_tokens`, optional `reasoning_effort`); retries HTTP 429
  and 5xx after `retry-after` (else 2, 4, 8 s; at most 60 s, 4 retries);
  clear errors for a missing or rejected key (401), unknown model (404),
  network failure and malformed replies; `preload()` checks that the model
  is listed at `GET /models`. The key is sent only as a header and never
  recorded.
- Settings: `answer_backend` (`ollama` default, or `openai_compatible`),
  `llm_base_url` (Groq), `llm_model` (`qwen/qwen3.8-27b`), `llm_api_key`
  (secret; `OPSMIND_LLM_API_KEY` or `OPSMIND_GROQ_API_KEY`, `.env` only),
  `llm_reasoning_effort` (`none`: no thinking tokens for Qwen 3 on Groq;
  gpt-oss needs low/medium/high), `llm_timeout_seconds`.
- CLI: `make_generator` chooses the backend; it refuses a hosted model when
  the documents folder is a `private` folder. Eval and chat show the model
  as `qwen/qwen3.8-27b @ api.groq.com`; run info records the backend; the
  answer cache key includes the host.
- Pytest marker `hosted` (skipped by default): `pytest -m hosted` checks
  the key and model with one tiny request.

Groq free-tier limits seen on 2026-12-08 for qwen/qwen3.8-27b: 30 requests
per minute, 1,000 per day, 8,000 tokens per minute, 200,000 per day; one
eval run is roughly 35,000 tokens, so about 5 runs a day.

## 2026-12-08 — Step 31: what OpsMind can still get out of the 3B model (experiments)

Tushar asked for better, to-the-point answers before trying a bigger model.
New tool: a sandbox stand-in for `opsmind eval` running the same model file
(Qwen's official qwen2.5-3b-instruct Q4_K_M GGUF, the quantisation behind
Ollama's `qwen2.5:3b`) with llama.cpp, temperature 0, seed 0, 2 CPU cores
(`/home/claude/lab/run.py`, not in the repo). Baseline with Step 30 code:
49/61 (development 33/37, held out 16/24) versus 52-53 on the PC; mostly the
same failures, so it is a fair place to compare ideas, but winners must be
confirmed on the PC. Every idea was judged on development questions only.

| Idea | Result | Kept? |
| --- | --- | --- |
| Index the policy title with each passage | right section first: development 32 -> 30/33, held out 16 -> 16/21 | No |
| Prompt: direct answer first ("Yes"/"No"), then every condition in the passages' words | development 33 -> 29/37: the model wrote "No" followed by the refusal sentence (trv-005, sec-005, gift-007) and dropped more conditions | No |
| Self-correction: when the meaning check flags a sentence, tell the model which and ask once for a rewrite; keep it only if better | development 33/37 unchanged: all 5 rewrites were the refusal sentence, so none was kept | No |
| Quote the confirming passages' condition sentences the answer left out | all: required facts 69 -> 74/81, but 32 answers grew by ~29 words, often off the point; with a relevance cut-off (question-sentence similarity >= 0.3-0.6, at most 2): development 42 -> 43-44/47 | No (too little for the length) |

Conclusion: the remaining failures are the 3B model's reasoning and
omissions; OpsMind-side changes now give little or make it worse. The
passages shown before each answer already hold 47/47 required facts on
development questions (answers: 42). Next accuracy gain: a bigger answer
model.

Grading fix found while reading the answers: trv-003 "No, you cannot fly
business class ... as it does not meet the requirement of more than 10
hours" passed (12 is more than 10). trv-003 now also forbids saying business
class is not allowed (`evals/README.md`). This can lower scores; it makes
them honest. Written to the PC; 253 fast tests pass.

## 2026-12-08 — Step 30 measured: qwen2.5:3b, two runs

Checks on the temporary PC: `ruff` clean, `pytest` 253 passed,
`pytest -m integration` 9 passed (the meaning-check model downloaded;
Hugging Face's Windows symlink warning is harmless). Commit `c5b6fca`,
pushed.

| Run | Passed | Development | Held out | Behaviour | Flagged: wrong | Flagged: correct | Median time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261208T194127Z` | 53/61 | 36/37 | 17/24 | 59/61 | 1/1 | 9/43 | 14.3 s |
| `20261208T195521Z` | 52/61 | 36/37 | 16/24 | 59/61 | 1/1 | 9/42 | 12.2 s |

- Passed rose from 48-49 to 52-53 only through scoring: trv-005, sec-001
  and sec-010 (correct answers that word overlap called unsupported) now
  count, and exp-010's pattern was widened. The model's answers are the
  same as with Step 29.
- The real change is labelling. The four wrong 3B answers are now all
  flagged, and in each the false sentence itself is the flagged one:
  sec-004 `contradicted` (c=0.99), gift-002 "you cannot keep the EUR 30
  wine" not confirmed (its true register sentence confirmed), leave-016 "by
  Tuesday would meet the requirement" not confirmed, gift-006 (EUR 80 meal
  limit for a watch) not confirmed. With Step 29, sec-004 and gift-006 were
  shown as `answered`.
- False flags (9 of ~42 passed answers, as measured offline): sentences
  that apply a rule to the asker ("so you cannot use them in June", "you
  would not get the full 20 days", "no, you cannot go to the dinner") and
  sentences combining two documents (cross-002).
- About 1-2 s more per question.
- Remaining failures: leave-001 and trv-006 omit a condition; gift-002,
  gift-006, leave-016, sec-004 reason wrongly (now flagged); cross-001
  refuses; trv-008 by design; gift-004 varies.

## 2026-12-08 — Step 30: meaning check (NLI) on every answer sentence

Measured first, in the sandbox, on 115 distinct saved answers from today's
eight runs (1.5B on Step 28, 3B on Step 29; refusals left out). Labels from
reading each answer: 23 contain a false claim (14 with forbidden claims plus
9 found by reading, e.g. "you cannot keep the EUR 30 wine", "submitting by
Tuesday is enough", "a EUR 20 gift card is within this limit"), 92 are
correct (passed, or true but incomplete); gift-004 (3B) left out as
borderline. Each sentence was checked against each of the 3 retrieved
passages (the passages the answer was written from).

| Check | Wrong answers flagged | Correct answers flagged | Time per pair (4 threads) |
| --- | --- | --- | --- |
| Word overlap (Step 26-29) | 3/22 | 11/93 | - |
| cross-encoder/nli-deberta-v3-xsmall | ~20/22 | 66-80/93 | fast |
| cross-encoder/nli-deberta-v3-small | 20/22 | 67-77/93 | 140 ms |
| cross-encoder/nli-deberta-v3-base | 16-19/22 | 51-61/93 | 286 ms |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | 17-18/22 | 18-33/93 | 199 ms |
| MoritzLaurer/DeBERTa-v3-large-...-ling-wanli | 15-16/22 | 18-31/93 | slower |

(The first rows used 22/93 before one label was corrected; ranges cover
thresholds 0.3-0.7 and with/without the question.) Chosen:
MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (MIT, pinned revision
`6f5cf0a`), entailment and contradiction thresholds 0.5, each passage
separately, leading "Yes,"/"No," removed. Results changed little with the
threshold, so the choice is not fragile; note the labels and thresholds were
chosen on answers that include held-out questions.

Integrated version re-checked on the same 115 answers through
`cite_by_opsmind`: wrong answers flagged 18/23 (6 as contradicted, 6 partly
supported, 6 unsupported), correct answers flagged 17/92 (2 contradicted).
Median 0.58 s per answer (one 28 s outlier, most likely the first call
before warm-up). Misses: two "Yes, ..." answers whose rest is true
(leave-015, leave-016 1.5B), the off-topic salary answer (copies a real
passage), and a superseded-version answer (old index). Most false flags
are answers that apply a rule to the user's case ("No, you cannot go to the
dinner", "you would not get the full 20 days").

Done (written to the PC; sandbox: 253 fast and 9 integration tests pass):

- `generation/verification.py`: `NliScorer` (pinned, local copy first,
  float32 on CPU), `check_sentences` -> confirmed / contradicted /
  not_confirmed per sentence, one batch per answer.
- `cite_by_opsmind` with a verifier: a sentence is cited only if a passage
  entails it; new status `contradicted`. Without a verifier, word overlap as
  before, now also counting the document's title and version as support
  (fixes sec-001).
- Setting `verify_answers` (default on). `opsmind chat/ask/eval` load the
  model once and warm it up; the CLI marks "!! Contradicts the policy text"
  and "! Not confirmed by the passages".
- Evaluation: `partly_supported`, `unsupported` and `contradicted` count as
  answering; new summary line "Flagged for checking: wrong answers x/y,
  correct answers x/y" (wrong = forbidden claim, correct = passed);
  `results.jsonl` records each sentence's verdict and scores.
- exp-010's fact also accepts "does not list the items" (evals/README.md).

## 2026-12-08 — Step 29 measured: qwen2.5:3b, four runs

Checks on the temporary PC: `ruff` clean, `pytest` 243 passed,
`pytest -m integration` 8 passed, `opsmind index` 34 sections from 5
documents (left out NEX-FIN-TRAVEL-001 v1.0). Commit `3fa55f5`, pushed.
All four runs used qwen2.5:3b (the terminal variable was already set; no
1.5B run on Step 29, and no 3B run on Step 28, so the gain cannot be split
between Step 29 and the model).

| Run | Passed | Development | Held out | Facts | Forbidden | Median time |
| --- | --- | --- | --- | --- | --- | --- |
| `20261208T160115Z` | 49/61 | 34/37 | 15/24 | 73/83 | 1 | 11.0 s |
| `20261208T161628Z` | 48/61 | 34/37 | 14/24 | 72/83 | 1 | 8.8 s |
| `20261208T162650Z` | 48/61 | 34/37 | 14/24 | 72/83 | 1 | 8.9 s |
| `20261208T171424Z` | 49/61 | 34/37 | 15/24 | 73/83 | 1 | 14.6 s |

Behaviour 56/61 in every run (refused 10/10); right section first 48/54,
in top 3 53/54. Only gift-004 changed between runs. For comparison, 1.5B
on Step 28: 34-36/61.

The 12 failures of the last run, read one by one:

- Correct answers marked `unsupported` by our word-overlap check (3):
  trv-005 ("mileage rate ... EUR 0.30 per kilometre", overlap 0.4),
  sec-010 ("give" vs "share"), and sec-001, a side effect of Step 29: the
  model now names the document ("according to the Information Security
  Policy (version 1.0)"), and those words are not in the passage text.
- Wrong answers marked supported (4): sec-004 ("does not apply to
  contractors as it ... applies to all employees, contractors ..."),
  gift-002 ("you cannot keep the EUR 30 wine as it exceeds the limit of
  EUR 20"), leave-016 ("submitting by Tuesday would meet the
  requirement"), gift-006 (used the EUR 80 client-entertainment limit; the
  gifts section was not retrieved at all).
- Incomplete (3): leave-001 omits the HR exception, trv-006 omits the line
  manager, exp-010 says the slip "does not list the items" instead of
  "itemised" (correct; the fact pattern is too narrow).
- By design or refusal (2): trv-008 (old version not searched), cross-001
  (refused a two-document question although both passages were found).

Conclusion: retrieval is no longer the main problem (only gift-006). The
check that labels answers is wrong in both directions: it calls 4 wrong
answers supported and 3 correct ones unsupported.

## 2026-12-08 — Step 29: document names in the prompt, current versions only

Step 28 verified on the temporary PC: `ruff` clean, `pytest` 235 passed,
`pytest -m integration` 8 passed, `opsmind index` 41 sections from 6
documents; commit `f989f5d`, pushed. Search on the PC matched the sandbox
(right section first 44/54, in top 3 53/54).

Baseline, qwen2.5:1.5b, Step 28 code, three runs (`.env` and the terminal
still selected 1.5B; the planned 3B baseline was not run):

| Run | Passed | Development | Held out | Behaviour | Facts | Forbidden | Median time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (`20261208T142409Z`) | 36/61 | 25/37 | 11/24 | 57/61 | 55/83 | 10 | 4.46 s |
| 2 (`20261208T143102Z`) | 35/61 | 24/37 | 11/24 | 55/61 | 56/83 | 8 | 4.10 s |
| 3 (`20261208T143537Z`) | 34/61 | 23/37 | 11/24 | 54/61 | 56/83 | 9 | 3.52 s |

- Same settings, four questions changed result between runs (trv-005,
  exp-009, gift-005, off-001): differences of 2 or fewer on 61 questions
  are noise.
- All 51-54 citations were "supported", yet about 15 answers per run were
  wrong ("you receive the full 20 days", "you can accept a EUR 20 gift
  card", "hotel limit is EUR 150", "the security policy does not apply to
  contractors"). Word-overlap support says nothing about correctness.
- Cause found by reading the answers: in the default style each passage
  reached the model as `<source section="1. Scope">` with no document name
  or version, harmless with one document, misleading with six (sec-004,
  cross-001, trv-002/005/008, gift-006). Superseded travel v1.0 was also
  searched.
- Our own mistakes: sec-002 "No, the policy does not specify a change
  schedule ..." was taken as a refusal; sec-010 "No, you should not give
  your password to IT support" was marked unsupported ("give" vs
  "share"; left for the Stage 3 meaning check).
- Decision (Tushar): accuracy first, speed later. Hosted models (Groq free
  tier, ~1,000 tokens/s for gpt-oss-20b) discussed and postponed; never
  send real company documents through a free tier.

Done (written to the PC; sandbox: 243 fast and 8 integration tests pass):

- `Chunk.title`; chunks and the Chroma index store the document title.
  Each passage now reaches the model as
  `<source document="Business Travel Policy (version 2.0)" section="4. Hotels">`
  (both styles). One prompt rule added: passages can come from different
  policies; use only those about the question.
- `loader.select_current`: metadata `status` is `current` (default) or
  `superseded`; anything else is an error naming the file; two current
  versions of one document are an error. `build_index` leaves superseded
  versions out unless `OPSMIND_INDEX_SUPERSEDED=true`; `opsmind index`
  prints what it left out.
- Index format 2 recorded in the collection: an index built before Step 29
  is refused with "Rebuild the index with: opsmind index".
- A reply starting with yes/no is never taken as a refusal.
- Eval summary: kind column fits the longest name; run info records
  `index_superseded`.

Search with current versions only (sandbox, real search model): right
section first 30 -> 32/33 (development), 14 -> 16/21 (held out); in top 3
unchanged (33/33, 20/21). Known loss: trv-008 ("did the hotel limit
change?") cannot pass while old versions are not searched.

## 2026-12-08 — Step 28: a real test set (6 documents, 61 questions)

Decision (2026-12-07 evening, Tushar): make OpsMind accurate and
enterprise-level before building the API or deploying. Roadmap reordered
(see CLAUDE.md): test set, retrieval, catching wrong answers, enterprise
basics, then API, UI and deployment.

Temporary PC today: 5.3 GB memory free (2.6 GB yesterday), so qwen2.5:3b
fits comfortably; a 7B model (~4.7 GB) still does not.

Done (written to the project; sandbox: `ruff` clean, 235 fast tests and
8 integration tests pass):

- Four new synthetic documents in `data/sample/`: Expense Reimbursement
  (NEX-FIN-EXP-001), Business Travel v1.0 (superseded) and v2.0 (current,
  NEX-FIN-TRAVEL-001), Information Security (NEX-IT-SEC-001), Gifts and
  Hospitality (NEX-LEG-GIFT-001). Metadata now has `status` (`current` /
  `superseded`); the leave policy got `"status": "current"`. 41 sections
  in total, longest 75 tokens.
- `evals/questions.jsonl`: 61 questions (37 development, 24 held out; 10
  must be refused). New kinds: version traps, version change, exceptions,
  tricks and false premises, multi-section and cross-document answers,
  off-topic questions that look like policy questions (salary hike, notice
  period, work from home). leave-001 now also forbids "provided it is
  written approval from HR" (yesterday's 1.5B answer); leave-015 asks this
  directly.
- Evaluation: `document_id` / `document_version` per question; a retrieved
  section counts only from that document and version (section names such as
  "1. Scope" repeat). Summary shows passed by split and by kind (weakest
  first); `results.jsonl` records kind and split.
- New tests: every expected section exists in the sample documents; both
  splits cover every document and include refusals. Baseline tests (legacy
  retrieval, CLI index) now name the leave policy file or the new counts.

Retrieval baseline, measured in the sandbox with the real search model
(top 3, no answer model):

| Measure | Development | Held out |
| --- | --- | --- |
| Right section first | 30/33 | 14/21 |
| Right section in top 3 | 33/33 | 20/21 |
| Required facts in the top passage | 39/47 | 23/36 |
| Required facts in the passages shown first | 47/47 | 31/36 |

- The held-out numbers are clearly lower: the development questions were
  written alongside the system and flatter it.
- Superseded travel v1.0 ranks first for 4 of the 10 travel questions
  (hotels, flights x2, mileage) and appears in the top 3 for all 9 that
  are about the travel policy. The model is being handed old rules first.
- Questions that must be refused get top scores of 0.31-0.62, the same
  range as real answers: confirms a score threshold cannot reject
  off-topic questions.
- Two held-out gifts questions (gift-002, gift-006) rank the expenses
  "3. Receipts" section first; gift-006 does not find its section at all.

Next: Tushar runs the checks and two `opsmind eval` runs with qwen2.5:3b
(after `opsmind index`, since the documents changed); then Stage 2
(retrieval: current versions only, section titles, hybrid search,
re-ranking), measured on development questions only.

## 2026-12-07 — Step 27 verified on the temporary PC (qwen2.5:1.5b)

Checks: `ruff check .` clean, `ruff format --check .` 42 files, `pytest` 225
passed, 10 deselected. Commit `24eefa7`, pushed.

`opsmind chat` (1.5B, model stopped first):

| Question | Passages shown after | Total | Notes |
| --- | --- | --- | --- |
| Keep unused holiday days | 0.03 s | 11.4 s (first words 7.8 s) | Answer misreads the policy, see below |
| Same question again | 0.02 s | 0.03 s | Reused from the cache |
| Carry-forward in two sentences | 0.02 s | 8.8 s | One sentence; omits HR exception |
| Salary hike after one year | 0.02 s | 9.7 s | Off-topic; answered, should refuse |

`opsmind cache info`: 3 saved answers (the repeat was not saved twice).

`opsmind eval` (1.5B): passed 9/13 (same as Step 26b); behaviour 13/13;
required facts 11/16 in answers, 13/16 in the top passage, 16/16 in the
passages shown first; supported citations 11/11; forbidden claims 1
(leave-009); median 4.22 s per question; passages shown after median
0.036 s.

Problems found by reading the chat output:

- Wrong condition, marked supported: "carry forward ... up to 5 days ...,
  provided it is written approval from Human Resources [S2]". The policy
  needs HR approval only for exceptions. Word overlap cannot detect a
  changed meaning.
- Off-topic question answered: the salary question retrieved "Annual
  entitlement" at 0.428, above `evidence_min_score` (0.3) and above the
  real carry-forward hit (0.414), so a score threshold cannot separate it.
  1.5B copied the passage; status `answered`.
- Minor: the cache line says "it first took 9.3 s" while the first run
  showed 11.4 s in total (the cache stores model time only).

## 2026-12-07 — Step 27: passages shown first, answer cache

Step 26b checked and committed by Tushar.

Measured first, in Claude's sandbox, on the 13 questions:

| Shown before the answer | Required facts | Extra time |
| --- | --- | --- |
| Best single sentence (embedding similarity) | 8/16 | ~30 ms |
| Best two sentences | 9/16 | ~30 ms |
| Top passage | 13/16 | none (already found) |
| Top two passages | 16/16 | none |

Sentence picking lost key facts (leave-009 picked "20 days" and not
"prorated"), so OpsMind shows whole passages. Sections are short because the
embedder rejects passages over 256 tokens.

Done (written to the project, 225 fast tests):

- `AnswerService.answer(..., on_evidence=...)`: the top `evidence_passages`
  (default 2) scoring at least `evidence_min_score` (0.3) are passed on as
  soon as search finishes, before the model starts. Lower-scoring passages are
  not shown first (parking question: top score 0.10).
- `generation/cache.py` `AnswerCache`: SQLite file
  `data/cache/answers.sqlite3` (git-ignored; holds document text). A saved
  answer is reused only for the same model and decoding settings and the same
  messages (prompt, passage sections and text, question ignoring case,
  spacing and final punctuation). Changed documents mean different passages,
  so old answers are not used. Cut-off answers are not saved; an unreadable
  file behaves as an empty cache. Reused answers are checked again by the
  current attribution code.
- CLI: "Policy text (found in X s)" before "Answer:"; "answer reused from an
  earlier identical question" with the original time; `opsmind cache info`
  and `opsmind cache clear`.
- `opsmind eval` never uses the cache; it reports facts in the passages shown
  first and the median time until they could be shown.

End-to-end check in the sandbox (real search model and index, stand-in model
server answering after 2 s): passages after 0.02 s; same question again with
different capitals answered in 0.02 s without calling the model; parking
question showed no passage. Re-scoring today's 3B answers: passages shown
first contain 16/16 required facts (3B's answers 15/16).

Not yet measured on the temporary PC; search time there will be higher than
in the sandbox.

## 2026-12-07 — Step 26 measured; Step 26b scoring fixes

Step 26 checks on the temporary PC: `ruff` clean, `pytest` 187 passed,
10 deselected; commit `57265ca`, pushed.

Real runs with the new default style (`opsmind_cites`, plain prompt):

| Model | Runs | Passed (as reported) | Passed after Step 26b re-score | Median time per question |
| --- | --- | --- | --- | --- |
| qwen2.5:1.5b | 3 | 8/13, 8/13, 8/13 | 9/13 (all three) | 4.4 s (first run), 2.8 s, 3.0 s |
| qwen2.5:3b | 2 | 10/13, 11/13 | 12/13, 12/13 | 7.2 s (first run), 4.5 s |

- 1.5B answers were word-for-word identical across the three runs (the old
  prompt varied between runs).
- 3B now passes leave-001 (HR-approval exception) and leave-003 (team
  coverage), which it missed with the old prompt. Both models now miss
  "based on team coverage" in leave-007, which passed before.
- The offline preview (1.5B 10/13) was too optimistic: with the new prompt
  1.5B drops conditions (leave-001, -003, -007).

Two scoring problems found by reading the answers (Step 26b, written to the
project, 200 fast tests):

- leave-010: "No, this annual leave policy does not apply to contractors."
  was marked `unsupported`: "apply"/"contractors" did not match
  "applies"/"Contractor" (overlap 0.4). Attribution now compares simple base
  forms (`base_form`: "-ies" -> "y", single trailing "s").
- leave-009: 3B's correct "you would not get the full 20 days" matched the
  forbidden pattern. The pattern now ignores the phrase after "not", "n't" or
  "never". Recorded in `evals/README.md`.

Real limitation found: 1.5B answered leave-009 "Yes, you receive the full 20
days ... [S1]" and attribution marked it supported (overlap 0.7). Word
overlap shows a sentence uses the passage's words, not that it agrees with
it. Only the evaluation's forbidden pattern caught this; a user would see a
cited wrong answer.

Recommendation: keep qwen2.5:3b as the default for correctness; next work on
speed that does not cost accuracy (instant evidence display, answer cache)
and a contradiction check.

## 2026-12-07 — qwen2.5:3b baseline; Step 26: OpsMind attaches citations

qwen2.5:3b, two runs (temporary PC, `model_cites` style, strict PASS):

| Measure | Run 1 | Run 2 |
| --- | --- | --- |
| Passed | 10/13 | 10/13 |
| Correct behaviour | 13/13 (answered 9/9, refused 4/4) | 13/13 |
| Required facts | 14/17 (top passage alone 14/17) | 14/17 |
| Forbidden claims | 0 (pattern gap, see below) | 0 |
| Supported citations | 8/12; 2 uncited sentences | 8/11; 3 uncited |
| Time per question | median 11.4 s, max 26.2 s (first includes loading) | median 9.8 s, max 12.4 s |

- 3B is consistent between runs and always uses the exact refusal sentence;
  1.5B is about twice as fast but often misformats citations.
- leave-009 (3B): "You are eligible for the full 20 days ... prorated" is
  self-contradictory and wrong; the forbidden pattern missed "eligible for the
  full". Pattern tightened. leave-008 no longer requires "through the HR
  portal" (not asked). Both changes recorded in `evals/README.md`.
- Neither model states more required facts than the top passage contains.

Step 26 (prepared, tested in Claude's sandbox; 187 fast tests):

- `generation/attribution.py`: shared sentence splitting, content-word
  overlap, removal of model-written citations in all observed forms
  (`[S1]`, `[Source 1]`, "According to source S1,", `[No]`), and
  `attribute()`: each sentence gets the single best-supporting passage
  (overlap >= 0.5, ties to the higher rank) or none.
- `answer_style` setting: `opsmind_cites` (default; plain prompt without
  citation rules or labels; OpsMind adds citations; statuses `answered`,
  `partly_supported`, `unsupported`) or `model_cites` (previous behaviour).
- Refusals recognised by meaning ("the documents do not specify ...") in
  both styles; not accepted when the reply contains a number or more than
  two sentences. "The policy does not apply to contractors" is not a refusal.
- CLI shows the answer with OpsMind's sources and flags unsupported sentences.
- Evaluation: `partly_supported` counts as answering; run info records the
  style and the prompt actually used.

Preview: today's raw answers re-checked offline with the same retrieval:

| Run | Strict PASS this morning | + refusals by meaning, questions corrected | + OpsMind citations |
| --- | --- | --- | --- |
| 1.5B run 1 | 6/13 | 9/13 | 10/13 |
| 1.5B run 2 | ~5/13 | 7/13 | 10/13 |
| 3B runs 1 and 2 | 10/13 | 10/13 | 10/13 |

Remaining failures are the same for both models: leave-001 (omits the
HR-approval exception), leave-003 (omits team coverage), leave-009 (July
proration). The preview uses answers written with the old prompt; the new
prompt still needs real runs.

## 2026-12-07 — Evaluation runner: `opsmind eval`; first results (qwen2.5:1.5b)

Done:

- `evals/questions.jsonl`: 13 questions on the Nexora policy (legacy 6
  plus 7 new); 9 answerable, 4 to be refused. Required facts and forbidden
  claims written as case-insensitive regular expressions (`all_of`).
  `evals/README.md` explains the format and the scores.
- `src/opsmind/evaluation/`: `dataset.py` (validated loading, errors name the
  line and field), `scoring.py` (behaviour, facts, forbidden claims,
  per-sentence citation support by word overlap >= 0.5, retrieval rank,
  no-LLM baseline = facts in the top passage), `runner.py` (runs all
  questions, a failure does not stop the run, summary, report to
  `artifacts/evals/<UTC time>/` with model, decoding, prompt and question-file
  hashes, git commit).
- A test checks that every reference answer passes its own patterns.
- `opsmind eval [--questions] [--split] [--top-k] [--limit]`.
- After the first runs: a stricter **PASS** (right behaviour, all required
  facts, no forbidden claim) added, because leave-009 got `ok` while making
  a forbidden claim.

Verified: `pytest` 159 passed, 10 deselected; commit `7b4680f`, pushed.
PASS measure: 160 passed (pending commit).

Two runs with qwen2.5:1.5b (both runs used 1.5B because `.env` set it;
temporary i7-8665U PC):

| Measure | Run 1 | Run 2 |
| --- | --- | --- |
| Passed (strict, re-scored) | 6/13 | not re-scored |
| Correct behaviour | 8/13 (answered 7/9, refused 1/4) | 6/13 (5/9, 1/4) |
| Required facts | 15/17 (top passage alone 14/17) | 15/17 (14/17) |
| Forbidden claims | 1 | 1 |
| Supported citations | 9/9; 6 uncited sentences | 7/7; 8 uncited |
| Retrieval: right section first / in top 3 | 11/12 / 12/12 | same |
| Time per question | median 7.0 s, max 10.6 s | median 4.4 s, max 10.1 s |

Findings from reading every answer:

- The model usually knows the facts; the main failures are citation
  format: no citation (leave-001), "According to source S1" (leave-008),
  "[Source 1]" (leave-011), "[No] [S1]" brackets (leave-003, leave-010).
- leave-005 and leave-012 were correct refusals in different words ("do not
  specify sick leave entitlement") and counted as `answered` because only the
  exact sentence counts as a refusal.
- leave-009 invented a calculation ("joined in July ... 9 months ... 15
  days"); the policy gives no calculation and July leaves about 6 months.
  Only the forbidden-claim check caught it.
- Same settings (temperature 0, seed 0) gave different citations for
  leave-010 and leave-013 between runs: single runs are not reliable; repeat.
- Run 1 was slower because qwen2.5:3b was still loaded (keep-alive) and the
  PC has 2.6 GB free memory; after `ollama stop`, median 4.4 s.
- With 1.5B, the answers add little over the top passage (15 vs 14 of 17
  required facts).

Decision (proposed): let OpsMind attach verified citations itself (sentence
to passage by word overlap) instead of asking the model to format them,
shorten the prompt accordingly, and recognise refusals by meaning; measure
before and after on both models. First: a qwen2.5:3b baseline, run twice.

## 2026-12-07 — Speed: chat session, streaming, keep-alive

Done:

- `opsmind chat`: loads the search model and index once, warms up the
  embedder, preloads the Ollama model, then answers questions until an empty
  line. A failed question prints an error and the chat continues.
- Answers stream word by word (`on_text` callback through `AnswerService`
  and `OllamaGenerator`, Ollama's line-by-line JSON stream).
- Ollama `keep_alive` sent with every request (setting `ollama_keep_alive`,
  default 30m; Ollama's own default is 5m).
- `Generation` now reports load / reading / writing seconds; the CLI prints
  "first words after" and the breakdown.
- `Embedder.load` tries the local copy first (no Hugging Face request, no
  warning), downloads only if missing; progress bar switched off.
- 15 new fast tests (streaming, errors mid-stream, preload, keep-alive,
  cache-first loading with stand-in libraries, chat loop with fakes).

Verified:

- `pytest`: 130 passed, 10 deselected. `pytest -m ollama`: 2 passed.
- `ollama ps`: model kept loaded ("25 minutes from now"), context 4096.
- Commit `7b4afc5`, pushed.

Timings in `opsmind chat` (temporary PC, see below; qwen2.5:3b):

| Question | First words | Reading | Writing | Total |
| --- | --- | --- | --- | --- |
| Annual leave days | 15.1 s | 393 tokens, 13.0 s | 20 tokens, 3.4 s | 18.5 s |
| Unused holiday days | 2.9 s | 393 tokens, 0.9 s (prompt cache) | 46 tokens, 8.1 s | 11.1 s |
| Public holidays | 6.9 s | 374 tokens, 4.9 s | 18 tokens, 3.1 s | 10.0 s |

- Question 2 had the same three passages in the same order as question 1,
  so Ollama reused its cached reading of the prompt (0.9 s instead of 13 s).
- These runs were on a temporary office PC (i7-8665U, 4 cores, DDR4-2400,
  2.6 GB free memory), not the i5-14400F used on 2026-12-04. Plain
  `ollama run` with Friday's 42-token prompt gave 6.1 tok/s writing and
  26 tok/s reading (Friday: 10.9 and 129), so the slowdown is the hardware,
  not OpsMind. The plain `ollama run` answer (no passages) again
  misdescribed carry-forward, a reminder of why passages are required.

## 2026-12-07 — Cited answers: `opsmind ask` (office PC, qwen2.5:3b)

Done:

- `src/opsmind/generation/answer.py`: passages labelled S1..Sn in
  `<source id=... document=... section=...>` blocks; system prompt with five
  rules (sources only, cite every sentence, include limits/dates/conditions/
  exceptions, exact not-covered sentence, at most four sentences);
  citation parsing (`[S1]`, `[S1, S2]`, `[S2][S1]`, `[S1; S3]`); statuses
  `answered`, `not_covered`, `no_sources`, `uncited`, `unknown_citation`,
  `cut_off`; `AnswerService`.
- Settings `ollama_url`, `ollama_model` (default qwen2.5:3b),
  `ollama_context_tokens`, `ollama_timeout_seconds`, `answer_max_tokens`.
- `opsmind ask "question" [--top-k N]` prints the answer, status, timing and
  every source given to the model, marked cited / not cited.
- Bug found in real use and fixed: the model answered unanswerable
  questions with the not-covered sentence followed by `[S1]` (rule 2 asks
  for a citation after every sentence), and the status check reported
  `answered`. The sentence followed only by citations now counts as
  `not_covered`; any other added text still does not. 4 tests added.

Verified:

- `pytest`: 115 passed, 10 deselected. `pytest -m ollama`: 2 passed.
- Commits `d7777dc` (answers, ask) and `edc79c7` (not-covered fix), pushed.

Manual review of five questions (one synthetic document, top 3 passages):

| Question | Status | Facts | Citations | Time (total / model) |
| --- | --- | --- | --- | --- |
| Annual leave days | answered | Correct (20 days per calendar year) | Correct [S1] | 10.1 s / 8.0 s |
| Keep unused holiday days | answered | Correct (max 5, expire 31 March); omits the HR-approval exception | One block [S1, S2] at the end; S1 (entitlement) does not support it; first sentence uncited | 8.8 s / 6.7 s |
| Public holidays deducted | answered | Correct ("separate from the allowance"); does not say "no" explicitly | [S1, S2]; S2 (missing information) is irrelevant | 8.1 s / 6.1 s |
| Sick leave | not_covered | Correct refusal | [S1] = missing-information section, appropriate | 16.4 s / 14.3 s |
| Parking fee | not_covered | Correct refusal | [S1], acceptable | 8.1 s / 6.0 s |

Findings:

- 5 of 5 factually correct; no invented facts. Better than the legacy
  project: the carry-forward condition is no longer wrong, and the
  public-holiday question no longer fails.
- Weaknesses: over-citation (2 of 3 answers cite an unrelated source),
  citations grouped at the end instead of per sentence, one omitted
  exception. The status check cannot detect over-citation; that needs a
  sentence-level citation check in the evaluation step.
- Even with the wrong section ranked first, the model found the
  carry-forward answer in S2.
- About 2 s of each run is loading the embedding model; a long-running
  service (Phase 4) would load it once. The first question after a pause
  is slower (16.4 s).
- Five questions on one document are not evidence of general quality.

## 2026-12-04 — Ollama generator (end of day)

Done:

- Added `httpx>=0.27` and a pytest marker `ollama` (skipped by default;
  run with `pytest -m ollama`).
- `src/opsmind/generation/base.py`: `Message`, `Generation` (text, model,
  token counts, seconds, hit_token_limit, settings), `Generator` protocol,
  `GenerationError`.
- `src/opsmind/generation/ollama.py`: `OllamaGenerator` using `/api/chat`
  with explicit settings (temperature 0, seed 0, repeat_penalty 1.0 instead
  of Ollama's 1.1 default, num_ctx 4096, num_predict). Refuses prompts that
  may have been truncated; clear errors when Ollama is not running, the
  model is missing, or the server fails.
- `tests/test_ollama.py`: 11 fast tests with `httpx.MockTransport` standing
  in for Ollama, plus 1 real-Ollama test.

Verified on the office PC:

- `pytest`: 86 passed, 9 deselected. `pytest -m ollama`: 1 passed (6.35 s,
  qwen2.5:3b).
- Commits `44d2bbb` (generator) and `ca955eb` (docs), pushed.

Next session: on the personal laptop (see "Laptop setup" in CLAUDE.md).

## 2026-12-04 — Phase 3 started: Ollama installed and measured (office PC)

Done:

- Installed Ollama 0.40.21 on the office PC (local use only, no account).
- Pulled `qwen2.5:3b` (1.9 GB) and `qwen2.5:1.5b` (986 MB).

Measured with a 42-token prompt and a ~40-50 token answer (`--verbose`):

| Model | Writing (eval rate) | Reading (prompt eval rate) | First-load time |
| --- | --- | --- | --- |
| qwen2.5:3b | 10.9 tokens/s | 129 tokens/s | 2.1 s |
| qwen2.5:1.5b | 20.3-20.6 tokens/s | 248 tokens/s | 1.3 s |

- Second run of the 1.5B: load 3.6 ms (model stays in memory) and the
  repeated prompt was cached.
- Estimated real RAG answer (~600 prompt tokens, ~80 answer tokens):
  about 11-12 s with 3B, about 6-7 s with 1.5B. The 3-second target is not
  reachable on this CPU; it will be measured on the laptop GPU.
- Without policy text, both models answered from general knowledge and the
  1.5B invented a purpose for the policy. Shows why grounding and
  citations are required.

Decision: develop generation code on the office PC with `qwen2.5:3b` as
the default (correctness before speed); measure speed on the laptop.

## 2026-12-04 — Phase 2 complete: settings, retriever and command-line tool

Done:

- `src/opsmind/config.py`: `Settings` with pydantic-settings (`OPSMIND_`
  environment variables > `.env` > defaults; `top_k` 1-20, collection name
  at least 3 characters). `.env.example` committed. 8 tests.
- `src/opsmind/retrieval/retriever.py`: `TextEncoder` and `VectorStore`
  protocols, `build_index` (load, chunk, embed, store) and `Retriever`.
  6 tests with a word-counting fake encoder.
- `chroma_store.py`: `delete_collection` (works whatever model built the
  index) and a shared `_open_client` helper.
- `src/opsmind/cli.py` with the `opsmind` command: `opsmind index` deletes
  and rebuilds the index; `opsmind search "question" [--top-k N]` prints
  ranked passages with scores. 2 fast and 3 integration tests.

Verified on the office PC:

- `pytest`: 75 passed, 8 deselected. `pytest -m integration`: 8 passed.
- `opsmind index`: indexed 6 sections from 1 document into `data\index`.
- Sick-leave question: top hit "5. Missing information" (0.616).
- Known retrieval weakness reproduced: "Can I keep unused holiday days for
  next year?" ranks "2. Annual entitlement" (0.516) above
  "4. Carry-forward" (0.427), as in the legacy project. Candidate fix later:
  keyword (BM25) search combined with vector search, measured on a larger
  question set.
- Commits `fbb867e` (settings), `12e51ea` (docs), `159dee3` (retriever, CLI),
  pushed.

## 2026-12-04 — Vector search: in-memory reference and ChromaDB

Done:

- Added `SearchHit` (chunk, score, rank) to `models.py`. Score is cosine
  similarity, not a confidence.
- `src/opsmind/retrieval/vector_store.py`: `InMemoryVectorStore` (exact
  NumPy ranking, stable ties) plus shared checks `check_vectors` and
  `check_top_k`. 17 fast tests.
- Copied `evals/baseline_minilm_development.json` from legacy; an
  integration test reproduces its four questions.
- Added `chromadb>=1.5,<2` (1.5.9 installed, same as legacy).
- `src/opsmind/retrieval/chroma_store.py`: `ChromaVectorStore`, persistent,
  cosine space, telemetry off, no built-in embedding function. Records the
  embedding model and revision in collection metadata and refuses to open
  with a different model. Rejects duplicate IDs (ChromaDB itself silently
  ignores IDs it already has, and errors on repeated IDs in one `get`).
  12 fast tests incl. parity with the in-memory store on 60 random vectors,
  plus 1 integration test on the real policy.

Verified:

- `pytest`: 59 passed, 5 deselected. `pytest -m integration`: 5 passed.
- Legacy baseline reproduced on the office PC with current library versions:
  same top-3 sections for all four questions, scores within 0.001.
- Commits `10c4bbc` (in-memory search), `c720822` (docs), `a7dc729`
  (ChromaDB store), pushed.

## 2026-12-04 — Loader, ML dependencies and embeddings

Done:

- `src/opsmind/ingestion/loader.py`: loads `name.txt` with its
  `name.meta.json` (required: `document_id`, `title`, `version`; other
  values must be strings). Rejects missing metadata, blank fields and
  duplicate ID+version. Added `nexora_leave_policy_v1.meta.json`. 12 tests.
- Added dependencies `numpy>=2.0` and `sentence-transformers>=5.0`.
  Installed on the office PC: torch 2.15.0+cpu, sentence-transformers 6.3.0,
  transformers 5.26.0, numpy 2.5.5. CI installs CPU-only torch.
- pytest now skips tests marked `integration` by default; run them with
  `pytest -m integration`.
- `src/opsmind/retrieval/embeddings.py`: `Embedder` with the pinned MiniLM
  revision, CPU only, unit-length float32 vectors, rejects texts over the
  256-token limit instead of truncating. 6 fast tests with a fake model,
  3 integration tests with the real model.

Verified:

- `pytest`: 29 passed, 3 deselected. `pytest -m integration`: 3 passed in
  22.7 s on the office PC (first run included the ~90 MB model download).
- The sick-leave question ranks "5. Missing information" first; the
  leave-days question ranks "2. Annual entitlement" first.
- Commits `37a5199` (loader), `219d78b` (docs), `f1d395d` (dependencies, CI),
  `154233a` (embedder), pushed.
- Hugging Face symlink warning on Windows is harmless (cache uses copies).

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
