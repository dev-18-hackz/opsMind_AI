# OpsMind — Stage 1 audit (before Step 33)

Date: 2026-12-09. Code inspected: the working tree on the office PC (`opsmind-ai`, last
commit `4de0817`, Step 32). Run records inspected: `artifacts/evals/20261208T194127Z`,
`…195521Z` (qwen2.5:3b, Step 30) and `…221933Z`, `…222240Z` (qwen/qwen3.8-27b, Step 32).

Nothing in `src/` or `tests/` was changed. Every number below was measured in the sandbox
today unless marked *reported*. The scripts that produced them are in `evals/analysis/`
(see the last section).

## 0. Summary

| # | Finding | Kind | Severity |
| --- | --- | --- | --- |
| F1 | The PASS grader accepts answers with no policy content: 6 of 51 answerable questions pass with "No, that is not allowed." or "Yes, that is allowed." | Verified defect | **High (P0)** |
| F2 | "Flagged correct/wrong" is not a validator error rate: both labels are proxies from the same lenient grader | Verified defect | High |
| F3 | The NLI check mixes up *correct* with *grounded*, and its errors are mostly on the right passage, not missing passages | Verified, measured | High |
| F4 | The hosted-model guard can be bypassed: an index built from `data/private` is sent to Groq when `documents_dir` points elsewhere | Verified defect (demonstrated) | **High (security)** |
| F5 | `opsmind index` deletes the old index before building the new one | Verified defect | Medium |
| F6 | Run records cannot identify the code that produced them (uncommitted changes not recorded; no retrieved passages saved) | Verified defect | Medium |
| F7 | Dependencies are not locked; the Ollama model is identified by a mutable tag | Verified | Medium |
| F8 | Retrieval "hit" counts a question as found when only one of its needed sections is retrieved | Verified defect | Medium |
| F9 | "Current version" is a manual flag; effective dates and supersession metadata are ignored | Verified gap | Medium (High for real HR use) |
| F10 | The answer cache does **not** have the department A/B problem; its real gaps are small | Verified (premise rejected) | Low |
| F11 | Prompt-injection handling is minimal and untested | Risk | Medium |
| F12 | Documentation drift (`evals/README.md` says v1.0 is indexed on purpose; it is not since Step 29) | Verified | Low |

Baseline health in the sandbox: `ruff check` clean, `ruff format --check` clean (44 files),
`pytest` **267 passed**, `pytest -m integration` **9 passed**. This matches the PC. Passing
tests say the code does what its tests say; they say nothing about answer correctness.

**Three of my own earlier conclusions do not survive this audit** (details in §5):
multi-passage NLI as the next step, threshold recalibration for the 27B model, and the
claim that remaining failures are mainly model reasoning.

## 1. Implementation map (history vs code)

| Claimed in history | In the code | Status |
| --- | --- | --- |
| Structural chunking, exact offsets, stable IDs | `ingestion/chunking.py`: headings `^\d+\. `, IDs `doc:version:index`, joins reproduce the text | Implemented; only handles flat numbered sections |
| Required metadata, duplicate rejection | `ingestion/loader.py` | Implemented |
| Version awareness | `loader.select_current`: `status` = current/superseded; `effective_date`, `superseded_by`, `supersedes`, `classification` are loaded but **never read** | Partial |
| Pinned embedder, model check on the index | `embeddings.py`, `chroma_store.py` | Implemented |
| Citation-grounded generation | `answer.py` `cite_by_opsmind` | Implemented |
| Answer cache with full identity | `cache.py`, `cli.load_answer_service` | Implemented (see F10) |
| Hosted backend with private-data guard | `cli.make_generator` | Implemented; guard is bypassable (F4) |
| Retries / backoff | `openai_compatible.py`: retry-after, else 2/4/8 s, at most 4 | Implemented; no jitter, no circuit breaker (acceptable for a CLI) |
| Sentence-level NLI | `verification.py` | Implemented; per sentence, per passage, max over passages |
| Claim decomposition | — | **Missing** (sentences, not claims) |
| Multi-passage evidence | — | Missing (and see §4-B: not the bottleneck) |
| Reproducible run records | `runner.write_report`, `cli.run_eval` | Partial (F6) |
| Dev/held-out separation | `split` field | Exists in data; not respected in practice (§4-A) |
| Evaluator versioning | — | Missing (only the question-file hash) |
| Authorization / tenants | — | Missing everywhere (not only in the cache) |
| Observability | Per-stage timings printed; no structured log | Partial; fine for a CLI |

## 2. Findings in detail

### F1 — The PASS grader is lenient enough to pass wrong answers (High, P0)

**Evidence** (`evals/analysis/grader_leniency.py`, run against `evals/questions.jsonl` — since
2026-12-09 archived as `evals/archive/questions_2026-12-08.jsonl` — sha
`c1109cec…`):

| Wrong answer fed to the grader | Answerable questions it passes (of 51) |
| --- | --- |
| "No, that is not allowed." / "Yes, that is allowed." | **6** (exp-006, exp-007, sec-010, gift-003, gift-005, sec-004) |
| The reference answer of a *different* question | **17** |
| The reference answer with Yes/No flipped | **5** (e.g. leave-004 "Yes. Public holidays are separate …" passes) |

Root cause: many required facts are just `\bno\b|\bnot\b|n't\b|…`, which matches almost
any negative sentence; forbidden claims are often only `^\W*yes\b`.

Real consequence, not hypothetical: qwen2.5:3b's gift-003 answer passed in **both** Step 30
runs although it says "A gift card valued at EUR 20 is within this limit" (gift cards are never
allowed) and justifies the refusal with the EUR 50 limit, the wrong rule. The Step 30 labels in
PROGRESS.md themselves list this sentence as a false claim.

Impact: every historical PASS figure (34–36, 48–49, 52–53, 58) is an **upper bound** measured
with a grader that changed between steps (Step 26b, 30, 31). The 3B→27B gap may be real; its
size is not established.

Fix (evaluator v2, product untouched):

1. Rewrite yes/no facts as claim-specific patterns (gift-003 must mention cash equivalents /
   gift cards; exp-007 must mention fines).
2. Add **grader regression tests**: content-free answers, other questions' references and
   polarity flips must FAIL; every reference must PASS (already tested).
3. Re-score all saved runs with v2 (answers are on disk, no re-generation). Publish v1 and v2
   side by side; never overwrite v1 numbers.

Alternatives: an LLM judge (adds a second model with its own bias and cost; useful later as a
*second* opinion, not a replacement); human grading only (most accurate, does not scale, but is
the right tool for the claim-level set in F3).

Trade-offs / how it can fail: stricter regexes will reject some correct paraphrases (false
FAILs). Mitigation: each v2 change is checked against all saved answers and every new FAIL is
read by a person before the pattern is accepted.

Acceptance: the three leniency probes above give 0/51; all 51 references pass; v1 and v2
scores for the 4 audited runs are both recorded.

### F2 — The "flagged" metric is not a false-alarm rate (High)

`runner._flagging` labels an answer *correct* if it PASSed and *wrong* if a forbidden pattern
matched. Answers that are wrong without hitting a forbidden pattern are in neither group, and
PASSed-but-wrong answers (F1) count as correct. The Step 32 statement "11/48 correct answers
flagged" therefore cannot be read as the validator's false-positive rate. Fix: §4-E.

### F3 — What the NLI check actually gets wrong (High)

I recomputed retrieval and the NLI score of every (passage, sentence) pair for the 27B and one
3B run. The recomputed maxima match the logged ones for **142 of 142** sentences, so the check
is deterministic and the logs can be trusted.

Every non-confirmed sentence in the 27B run (13 sentences in 11 answers), by cause. *These
categories are my reading and need independent labels (§4-E) before they count as data.*

| Cause | Sentences | Example |
| --- | --- | --- |
| NLI error on the **right** passage (negation, paraphrase, quantifier) | 6 | leave-004 "public holidays are **not deducted**" vs "are **separate**": contradiction 0.81; trv-009 "Any rental car must be compact class" vs the passage saying exactly that: contradiction **0.89** |
| Contradiction raised by a passage that does not answer the question | 2 | gift-007 contradicted by the *Expense* receipts passage (EUR 25); trv-003 by *Travel approval* |
| Sentence correct only together with the next sentence | 1 (+trv-003) | leave-015 "you do not need HR approval …" (next sentence gives the exception): 0.998 |
| Applies the rule to the asker's facts (dates, "Berlin is not one of the cities") | 3 | leave-016, cross-002 hotel |
| Correct answer whose deciding passage **was not retrieved** | 1 | gift-002: "you can keep the gift" needs section 2 (EUR 50 limit), which was not among the 3 passages. The flag is *right*: the answer is correct but not grounded |
| Would be fixed by combining two retrieved passages | **0** | — |

Threshold calibration cannot fix this. In these runs a true contradiction (3B sec-004, 0.977)
and false ones (27B leave-015 0.998, trv-009 0.888) sit on the same passage-type at the same
confidence; no threshold separates them.

### F4 — Private documents can reach the hosted model (High, security)

`make_generator` refuses a hosted backend only when `documents_dir` contains a folder named
`private`. What is sent to Groq is whatever is in the **index**. Demonstrated
(`evals/analysis/private_guard_bypass.py`): index `data/private/salaries.txt` with Ollama,
then run with `documents_dir=data/sample` and the hosted backend → `make_generator` accepts,
and the retriever returns `HR-SAL 'CONFIDENTIAL: the CEO salary is EUR 900,000.'` for the
next question. Other bypasses: any folder not literally named `private`
(`data/confidential`, `data/HR-private`).

Currently no real document has been indexed, so no data has leaked; that is a fact about usage,
not about the code.

Fix: make the decision from the data actually being sent. Store `classification` per chunk
at index time; refuse to index a document without one; at request time the hosted generator
may receive a passage only if its classification is in an allow-list (`synthetic`, `public`).
Keep the folder check as a second line. Alternatives: separate indexes per sensitivity (good
later, more moving parts); check once at start-up over the whole index (cheaper, but a later
re-index in another process breaks it). The request-time check is the real boundary.
Failure mode: a mislabelled document. That is a process risk the code cannot remove; the
default for missing labels must be *deny*.

Acceptance: the demonstration script becomes a failing test before the fix and passes after;
tests for missing classification, mixed indexes, and every CLI path (`ask`, `chat`, `eval`).

### F5 — Re-indexing destroys the old index first (Medium)

`cli.run_index` calls `delete_collection` and then `build_index`. If building fails (a new
document over 256 tokens, bad metadata), the old index is gone; a query running at the same
time sees an empty or half-built index. Fix: build into a new collection name, then switch a
small pointer (or rename) after success. Acceptance: a test where the build fails leaves the
previous index searchable.

### F6 — Run records do not pin the evaluator (Medium)

The two Step 32 runs record `git_commit: 24c1a29`, yet PROGRESS.md attributes them to
`4de0817`, which "includes the trv-003 grading fix". The fix was uncommitted when the runs
happened, and nothing in the record says so. `results.jsonl` also does not store which passages
were retrieved, so failure analysis needs re-running retrieval (as done here). Fix: record
`git diff` hash and a dirty flag, an explicit `EVALUATOR_VERSION`, the question-file hash (already
there), and per question the retrieved chunk IDs and scores.

### F7 — Reproducibility of the environment (Medium)

There is no lock file. Installing from the same `pyproject.toml` today gave transformers
**5.27.0** in the sandbox versus 5.26.0 on the PC. Ollama models are referenced by tag
(`qwen2.5:3b`); a re-pull can change the weights without any record or cache-key change.
Fix: `uv lock` or `pip-compile` lock file; record the Ollama model digest in run info and the
cache namespace.

### F8 — Retrieval metric hides missing sections (Medium)

`expected_section_rank` is the rank of *any* expected section. Measured with current
retrieval: held out — first 16/21, any in top 3 **20/21**, all needed sections in top 3
**19/21**. gift-002 counts as a hit with half its evidence missing, and that missing section is
exactly why its 27B answer is ungrounded (F3). Questions with no `document_id` (cross-001)
accept a "1. Scope" section from *any* document. Fix: report all-sections recall separately;
give cross-document questions explicit (document, section) pairs.

### F9 — Version applicability (Medium now, High for real HR use)

"Current" is a manual flag. Travel v2.0 is effective 2026-07-01 and v1.0 is excluded, so a
question about a trip in May 2026 gets v2.0 rules. `effective_date` / `superseded_by` are
never validated (a `superseded_by` pointing to a missing version is accepted). trv-008
("did the hotel limit change?") is unanswerable by design. Recommendation for this
milestone: **design only**, with version-applicability questions added to the new test set
first; implement effective-date selection after evaluator v2 exists to measure it.

### F10 — Answer cache: the department A/B premise is wrong (Low)

The cache key (`cache.cache_key` + `AnswerService.answer`) is a SHA-256 over the model and
decoding settings and the exact messages: prompt, every retrieved passage's text, document
title, version and section, and the normalised question. Demonstrated
(`evals/analysis/cache_ab.py`): Department A (20 days) and B (25 days), shared cache file, same
question → two model calls, two different correct answers. An answer is shared only when the
model input is byte-identical, and then citations are re-attached to the *current* passages
and the NLI check re-runs on every hit, so a validator change needs no key field.

Answers to the mandate's questions: a hit = same model settings + same prompt + same
retrieved passages + same normalised question. Index/document version: covered through
passage text, title and version. Prompt: covered. Model config: covered (name, host, decoding);
**not** the Ollama weight digest (F7). Validator: re-runs, not needed. Tenant: no tenant
concept exists anywhere; once retrieval is filtered by permission, the content-addressed key
already isolates answers correctly. Concurrency: one `INSERT OR REPLACE` per answer, atomic in
SQLite; two simultaneous misses both call the model, last write wins, both correct.

Real residual gaps: (a) the property is only tested on raw messages, not through
`AnswerService`; a future change to `build_messages` could weaken it silently → add the A/B
test as a regression test; (b) no size or age limit, and question text plus passage text are
stored unencrypted in `data/cache/` → acceptable for synthetic data, needs a retention rule
before real documents; (c) Ollama digest. I recommend **not** adding tenant, index-version or
validator fields: they would duplicate what the content hash already guarantees.

### F11 — Prompt injection (Medium, risk)

Passages are wrapped in `<source>` tags with only `</source>` escaped; document titles and
section headings go into attributes unescaped; the prompt has no rule that passage text is data,
not instructions; no test document contains an injection. Nothing has been observed failing,
because nothing has been tried. Fix in this milestone: add injection documents to the new test
set (§4-A) and measure before changing prompts.

### Other observations (Low / unknown)

- Chunking only splits at `N. Heading`. All sections are ≤75 tokens and have no tables or
  sub-clauses, so the synthetic corpus makes chunking look solved. Behaviour on real PDFs is
  unknown.
- The "Document header" chunk is indexed and retrieved (3B sec-004 got the security header).
- The `.env` file was deliberately not read.

## 3. Risk register (re-prioritised after inspection)

| Priority | Item | Why this order |
| --- | --- | --- |
| P0 | F4 hosted-model guard | Confirmed security defect; small fix |
| P0 | F1/F2 evaluator v2 + grader tests | Every later measurement depends on it |
| P0 | F6 run provenance | Needed before any new number is trusted |
| P1 | NLI claim-level labelled set and confusion matrix (§4-E) | Needs independent labels |
| P1 | New sealed test collection (§4-A) | Old held-out set is used up |
| P1 | Oracle experiments (§4-D) | Needs gold evidence from evaluator v2, and the PC |
| P1 | F8 retrieval metric | Small, part of evaluator v2 |
| P2 | F5 build-then-swap index | Small; matters before any service |
| P2 | F7 lock file, model digest | Small |
| P2 | F9 version applicability | Design now, implement after it can be measured |
| P2 | F11 injection test cases | Goes into the new collection |
| P3 | F10 cache regression test, retention rule | Low risk today |
| Deferred | Multi-user, circuit breakers, structured logging | No service exists yet |

The mandate's initial order put cache authorization at P0. The evidence moves it to P3 and puts
the hosted-model guard there instead.

## 4. The five issues

### A — Evaluation contamination

Measured facts: held-out results were read and acted on in Steps 28–32 (PROGRESS.md: held-out
failures analysed by ID; the NLI model and thresholds were chosen on answers that include
held-out questions, as recorded at the time). The grader changed in Steps 26b, 30, 31 and 32.
So: yes, the evaluator has been a moving target; yes, scoring changes raised PASS (Step 30's
48–49 → 52–53 came entirely from scoring, as already recorded); no, the splits are no longer
independent; gold labels are imprecise (F1); the benchmark covers one document style.

Design:

1. **Freeze history.** Tag the current state; call it evaluator v1 (scoring code at
   `4de0817` + questions sha `c1109cec…`). Historical numbers stay, labelled "v1, lenient,
   held-out contaminated".
2. **Evaluator v2** (F1, F6, F8), with grader regression tests and an `EVALUATOR_VERSION`.
   Re-score saved runs; report v1 and v2 together.
3. **Splits:** old development → development; old held-out → *validation* (used to check a
   finished change, openly acknowledged as seen).
4. **New final test**: a new document collection, not rephrased questions: different
   structure (sub-clauses, a table, an amendment with an effective date, a department-specific
   variant, one document with an embedded instruction). Written ideally by someone other than
   me; its file hash committed, its content not shown to me and not run until the end of the
   milestone. Size: quality first, about 40–60 questions with exact gold evidence spans.
5. Adversarial cases live in development so they can be iterated on.

Risk: a small sealed set gives wide confidence intervals (about ±10–13 percentage points at 95% for n=60). Report
intervals, not just counts.

### B — Multi-passage evidence

Answers to the mandate's questions: sentences, not atomic claims (a sentence like gift-002's
carries 3 claims); each sentence is checked against every retrieved passage; no combination;
conditions/negation/temporal scope are left to the NLI model; a contradiction from any passage
beats "not confirmed" even if the passage is about something else; contradiction and
insufficient evidence are distinguished; one threshold for all models.

The decisive measurement is the last row of the F3 table: **0** of the 13 flagged 27B sentences would be
fixed by combining retrieved passages. The largest group is NLI error on the right passage.

Approaches compared:

| Approach | Fixes observed failures? | Cost | Risk |
| --- | --- | --- | --- |
| 1. Per-passage NLI (current) | — | — | Known: 6 of 13 errors on the right passage |
| 1b. Only let a passage *contradict* if it is about the claim (expected doc/section, or the passage that best matches it) | gift-007, trv-003 (2) | Small | May hide a real cross-document conflict |
| 1c. Give the NLI model the previous sentence or the question as context | leave-015, trv-003 (1–2) | Small | Longer inputs, possible new errors |
| 4. Hybrid: deterministic checks for numbers, amounts, durations, dates and negation; NLI for the rest | leave-016, cross-002 hotel, some of the 6 | Medium | Rules need their own tests |
| 2. Controlled multi-passage groups | 0 observed | Medium | False entailment from combined text |
| 3. Evidence graph | Unknown | High | Not justified at 34 chunks |

Proposal: build the labelled set first (§4-E), then test 1b, 1c and a minimal 4 on the
calibration split, keep what improves the validation split. Do not build 2 or 3 until a labelled
example needs them.

### C — Cache

See F10. The premise is wrong for this code; the fix is a regression test and a retention rule.

### D — Oracle experiments

Not run: the 27B model needs the Groq key (on the PC only) and 3B needs Ollama (on the PC).
Preparation I can do in the sandbox: a harness that takes gold evidence from evaluator v2's
evidence spans (B) and gold answers (C), outside the product code. What the saved data already
shows, with the lenient grader: 27B failed 3 questions — 1 retrieval (gift-006, section 2 not
retrieved), 1 by design (trv-008), 1 generation (cross-001 refused with both passages present);
and gift-002 passed but ungrounded because of the same retrieval miss. Retrieval is therefore a
larger share than "1 of 12" suggested.

### E — NLI confusion matrix

Not yet possible: it needs independent labels. Plan:

- Pilot set: the 142 sentences already scored here (27B + 3B), plus the second runs' distinct
  sentences. Each labelled on **two** axes: *correct* (true about the policy) and *grounded*
  (supported by the passages the model saw), plus cause category.
- Labeller: you, without seeing the validator's verdict; I label independently; we report
  agreement and settle disagreements. If I pre-labelled for you, the labels would not be
  independent of the system I designed.
- Split by **question ID** (not sentence) into calibration and validation, so near-identical
  sentences from two runs cannot sit on both sides.
- Report TP/FP/TN/FN, precision, recall, F1, specificity, FPR, FNR per model and per category
  (single/multi-passage, numerical, conditional), with counts shown, since many cells will be
  small.
- Baselines: word overlap, and a deterministic-only checker.

## 5. My earlier recommendations, reassessed

| Earlier position | Now | Evidence |
| --- | --- | --- |
| Multi-passage NLI is the next validator step | **Disagree.** Not before labels | 0 of 13 flagged 27B sentences need it |
| Recalibrate NLI thresholds for the 27B model (CLAUDE.md "Next") | **Withdraw.** | Same-confidence true and false contradictions (0.977 vs 0.998); per-model thresholds would hide the error |
| "With 27B the check gives more false alarms than catches" | **Partly wrong** | gift-002's flag is correct (ungrounded); leave-015 and trv-003 sentences overstate in isolation. Without labels, "false alarm" was an assertion |
| Step 31: remaining 3B failures are model reasoning; next gain is a bigger model | **Not established** | Measured on development questions with the lenient grader; no oracle run |
| Step 30: threshold choice "not fragile" | Weak | Chosen and checked on the same labels, including held-out answers (recorded then) |
| Grow the benchmark (230 questions) | **Disagree for now** | Gold precision is the bottleneck (F1); a new *collection* matters more than more questions |
| Compare 3B vs 27B only | Agree with the mandate: add no-LLM and oracle | Facts-in-top-passage baseline already exists; keep reporting it |
| Cache keyed only by question is a P0 vulnerability (previous review) | **Wrong for this code** | F10 demonstration |
| SQLite cache sufficient? | Yes for a single-user CLI | Revisit only with a service |
| Enterprise abstraction | Avoid: no tenant field, no graph, no LLM judge in this milestone | Nothing measured needs them |

## 6. Proposed stabilization milestone (order and dependencies)

1. **F4 guard fix** (security; independent of evaluation).
2. **F6 provenance** + **F7 lock file/digest** (no behaviour change).
3. **Evaluator v2**: gold rewrite, grader regression tests, all-sections retrieval metric,
   gold evidence spans; re-score saved runs; v1 and v2 published together.
4. **Claim-level labelled set** (needs you) → confusion matrix for the *current* validator.
5. Validator experiments (1b, 1c, 4) on calibration, judged on validation.
6. **Oracle harness**; you run A/B/C on the PC with 3B and 27B.
7. **New sealed collection** (needs a writer other than me) → final measurement.
8. F5 index swap, F10 cache regression test, F9 design note, F11 cases inside step 7.

Not in this milestone: new models, new retrieval components, API, UI.

## 7. Unresolved / not verifiable here

- Whether Groq's `seed` makes 27B answers repeatable across days (two runs agreed; not proof).
- Real-document behaviour (PDF/Word, tables, long sections): untested.
- Every cause label in the F3 table until independently labelled.
- The size of the true 3B→27B gap.
- No `.env` contents were read; key handling was reviewed in code only.

## Reproducing this audit

Sandbox: Python 3.12, `pip install -e ".[dev]"` (torch CPU), then from the repo root:

```text
python evals/analysis/grader_leniency.py evals/archive/questions_2026-12-08.jsonl
python evals/analysis/nli_pairs.py . 20261208T221933Z 20261208T194127Z   # -> artifacts/analysis_pairs.jsonl
python evals/analysis/retrieval_all_vs_any.py
python evals/analysis/cache_ab.py
OPSMIND_LLM_API_KEY=dummy python evals/analysis/private_guard_bypass.py  # no network call
```
