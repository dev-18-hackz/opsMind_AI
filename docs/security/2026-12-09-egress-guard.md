# Decision record: keeping private passages away from outside models

Date: 2026-12-09. Fixes audit finding F4 (`docs/audit/2026-12-09-stage1-audit.md`).
Status: implemented; verified in the sandbox and on the office PC (2026-12-09: Ruff clean,
293 fast and 9 integration tests passed, `pytest -m hosted` passed, index rebuilt in
format 3), and end to end against Groq: `opsmind ask` on the sample index sent the
synthetic passages and answered, after "0 indexed passage(s) are not cleared".

## 1. Threat model

**Asset:** the text of documents that may not leave this machine (classification
`internal`, `private`, or none at all).

**Boundary:** any model not on this machine. That means the hosted OpenAI-compatible API
(Groq) and, found during this work, **an Ollama server on another host**
(`OPSMIND_OLLAMA_URL=http://10.x.x.x:11434`), which had no check at all.

**What can go wrong (in scope):**

| # | Threat | Example |
| --- | --- | --- |
| T1 | Settings disagree with the index | Index built from `data/private`, then `documents_dir` set to `data/sample` (the demonstrated bypass) |
| T2 | Missing or wrong labels | No `classification`; a typo such as `"publc"` |
| T3 | Mixed index | Public and private documents in one collection; one private passage among the top 3 |
| T4 | Stale index | A document reclassified, edited, moved or deleted after `opsmind index` |
| T5 | Edited index metadata | The classification stored in ChromaDB changed by hand or by a bug |
| T6 | Conflicting provenance | The same text in a public and a private document |
| T7 | Bypassing the CLI | Code that builds a hosted generator, or an `AnswerService`, directly |
| T8 | Saved answers | A cache entry made from private passages before this fix |

**Out of scope (stated, not solved):**
- Someone who can edit the source `.meta.json` files can relabel a document. That is the same trust level as editing `.env`, and is a process control, not code.
- Private facts typed into the question by the user.
- Paraphrased private content. Passages are sent verbatim, so verbatim matching covers the real path.
- A compromised machine.
- The hosted provider's own handling of data.

## 2. Root cause (traced)

`ingestion/loader.py` read `classification` into `Document.metadata`, but never validated
it. `ingestion/chunking.py` built `Chunk`s without it. **That is where it was lost.**
`retrieval/chroma_store.py` therefore could not store it, and `generation/answer.py` joined
passages into the prompt with no idea of their origin. The only guard,
`cli.make_generator`, looked at a *setting* (the documents folder name), not at the data
being sent. The flaw was checking configuration as a proxy for data.

## 3. Alternatives considered

| Option | Catches | Weakness | Decision |
| --- | --- | --- | --- |
| Folder-name check (old) | Only `.../private/...` as the current setting | T1–T8 | Kept as a third, coarse line only |
| Index-level label ("this index is public") | T1 if the label is right | One wrong label exposes everything; T3, T4 | Rejected |
| Document-level provenance only (check at indexing) | T2 | T4, T5: the index is trusted after build | Not enough alone |
| **Chunk-level provenance, re-verified against the source file at request time (L1)** | T1–T5, T8 | Needs the caller to pass chunks; trusts the source `.meta.json` | **Adopted** |
| **Provider-boundary payload check (L2)** | T1, T3, T5, T6, T7, also independent of L1 | Verbatim match only; false positives on shared phrases | **Adopted** |
| Central DLP service (regex/PII detectors) | Some untagged secrets | Heavy, probabilistic, new dependency, false sense of coverage | Rejected for this project size |
| Filter private passages out instead of refusing | Keeps answering | Silently answers from partial evidence (wrong HR answer risk) | Rejected: refuse and say why |
| L2 ignores phrases also present in public documents | Fewer false refusals | Weakens T6; a mislabelled public copy passes both layers | Rejected (measured cost below) |

Why two layers: L1 knows *where* each passage came from but depends on callers using
`AnswerService`. L2 knows *what* is actually being sent and depends on nothing upstream.
Neither trusts settings. Mutation testing (§6) shows each layer alone stops the end-to-end
attacks.

## 4. What was implemented

**Classification source of truth:** each document's `.meta.json` field `classification`:
`public`, `synthetic`, `internal` or `private`. Any other value is an indexing error. Missing
means `unclassified`, which is usable with a local model and never sent outside.

**Provenance on every chunk** (`models.Chunk`): `classification`, `source_path` (absolute),
`source_sha256` (of the whole document text). Stored in the index; **index format 3**, so
older indexes are refused ("Rebuild the index"). A chunk read back without these fields is
`unclassified` with no source, and is therefore denied.

**Policy** (`config.outside_allowed_classifications`, env
`OPSMIND_OUTSIDE_ALLOWED_CLASSIFICATIONS`): default `["public", "synthetic"]`. `internal` /
`private` only if listed; `unclassified` cannot be listed (validation error).

**L1 `ProvenancePolicy`** (called by `AnswerService` before the cache lookup and before the
model): for every retrieved chunk:
1. its recorded classification is allowed;
2. the source file still loads;
3. it is the same document ID and version;
4. its text SHA-256 matches;
5. its classification in the file now equals the recorded one;
6. the chunk text equals the file's text at its offsets.

Any failure refuses the whole request (`EgressDenied`, naming documents and reasons, never
text). `AnswerService` refuses to be built for an outside generator without this check.

**L2 `PayloadGuard`** (inside `OpenAICompatibleGenerator.generate` and a remote
`OllamaGenerator.generate`, on the exact message text about to be sent): built at start-up
from *every* indexed chunk, re-verified like L1. Any chunk not verifiably allowed goes into a
deny-list of 8-word runs; chunks shorter than 8 words are matched whole. Words are lowercased
and punctuation and spacing ignored, so escaping or reformatting does not slip through. The
hosted generator cannot be constructed without a guard (required keyword); a remote Ollama
URL without one is refused. `PayloadGuard.unchecked(reason)` exists for tests that send no
documents; the CLI never uses it.

**Third line:** the old folder-name check is still in `make_generator`.

**Paths covered:** `opsmind ask`, `chat`, `eval` (all through `load_answer_service`), direct
`OpenAICompatibleGenerator`, direct `OllamaGenerator` with a remote URL, direct
`AnswerService`. `opsmind search` and `index` send nothing outside.

**Cache:** the L1 check runs before the cache lookup, so a saved answer made from private
passages is neither served nor used to skip the check.

## 5. Files changed

| File | Change |
| --- | --- |
| `src/opsmind/security.py` | New: policy, provenance check, payload guard, `EgressDenied`, `is_local_url` |
| `src/opsmind/models.py` | `Document.source_path`; `Chunk.classification`, `source_path`, `source_sha256` |
| `src/opsmind/ingestion/loader.py` | Validate classification; record the absolute source path; helpers |
| `src/opsmind/ingestion/chunking.py` | Copy provenance into each chunk |
| `src/opsmind/retrieval/chroma_store.py` | Index format 3; store and read provenance; `all_chunks()` |
| `src/opsmind/retrieval/vector_store.py` | `all_chunks()` |
| `src/opsmind/generation/answer.py` | `egress_check` before cache and model; required for outside generators |
| `src/opsmind/generation/openai_compatible.py` | Required `payload_guard`, checked before each request |
| `src/opsmind/generation/ollama.py` | Remote URL counts as outside; guard required and checked |
| `src/opsmind/config.py` | `outside_allowed_classifications` with validation |
| `src/opsmind/cli.py` | Builds both layers whenever passages would leave the machine |
| `.env.example` | Documents the new setting and remote Ollama |
| `tests/test_egress_security.py` | New: 26 adversarial tests on captured request bodies |
| `tests/test_openai_compatible.py`, `tests/test_cli.py` | Pass an explicit guard (constructor now requires one) |

Not changed: grader, questions, evaluation code, prompts, retrieval ranking, the audit,
historical run records, sample documents (all six already say `"classification":
"synthetic"`).

## 6. Results (sandbox, Python 3.12, CPU)

- Reproduction first: on the unchanged code the new test captured a request body to the
  hosted service containing the private passage (test failed as expected).
  The audit's own script `evals/analysis/private_guard_bypass.py` is left unchanged as
  evidence: it still shows the bypass on commit `4de0817`, and on the fixed code it stops
  with "A hosted model needs a payload guard built from the index". The regression test
  supersedes it.
- After the fix: `ruff check` clean, `ruff format --check` 52 files clean, `pytest`
  **293 passed** (267 before + 26 new), `pytest -m integration` **9 passed**.
- Mutation testing on a throw-away copy:

  | Disabled | Security tests failing (of 25 at the time) |
  | --- | --- |
  | Nothing | 0 |
  | L1 only | 7: the L1-specific tests; end-to-end attacks still stopped by L2 |
  | L2 only | 3: the L2-specific tests; end-to-end attacks still stopped by L1 |
  | Both | 18, including the exact audit bypass; the 7 that pass are positive controls and settings validation |
  | Source re-verification only | 3: stale, edited and tampered-metadata tests |

- False refusals on the real sample data (real embedder, all 61 eval questions, hosted path,
  mocked provider): **0 refused, 61 sent**; guard start-up about 0.1 s.
- False refusals with shared wording: adding one private document whose scope sentence
  shares "This policy applies to all employees of fictional Nexora Technologies" with the
  public policies: **4 of 61 refused** (sec-004, sec-006, off-003, off-006). Deliberate
  fail-closed behaviour, pinned by a test; the refusal message explains it.

Test map (request → test):

| Requested case | Test |
| --- | --- |
| Exact bypass | `test_audit_bypass_private_index_with_public_documents_folder_sends_nothing` |
| Private indexed before settings change; old index | same, and `test_an_index_built_before_classification_was_recorded_is_refused` |
| Missing classification / typo | `test_only_public_and_synthetic…[unlabelled]`, `test_a_misspelled_classification_is_rejected_when_indexing` |
| Mixed public and private results | `test_mixed_public_and_private_results_send_nothing` |
| Stale metadata | `test_reclassified_to_private_after_indexing…`, `test_text_changed_or_file_deleted…`, `test_index_metadata_edited_to_public…` |
| Direct hosted invocation | `test_a_hosted_generator_cannot_be_built_without_a_guard`, `test_direct_hosted_call_with_private_text…` (also a fragment and reformatted text) |
| Cached answers | `test_a_saved_answer_from_private_passages_is_not_served…` |
| Multiple classifications | `test_only_public_and_synthetic_passages_are_sent_by_default` (5 cases), `test_internal_and_private_need_explicit_permission…` |
| Conflicting provenance | `test_identical_text_in_a_public_and_a_private_document_is_not_sent`, `test_a_phrase_shared_with_a_private_document…` |
| Remote Ollama | `test_remote_ollama_counts_as_outside_this_machine` |
| Each command | `test_cli_ask_refuses`, `test_cli_chat_refuses_and_continues`, `test_cli_eval_records_the_refusal…` |
| Layer independence | `test_layer_two_blocks_even_when_layer_one_is_bypassed`, `test_layer_one_blocks_even_when_layer_two_checks_nothing` |
| Positive controls | allowed text *is* seen in the payload (`reindexing…allows it again`, local Ollama, public text in direct call) |

## 7. Remaining limitations

1. **Trust in `.meta.json`.** The design verifies the index against the source files, not
   the source files against reality. Mislabelling a document as `public` sends it out. A
   review or sign-off process for classifications is needed before real documents.
2. **Verbatim matching only (L2).** Fragments of 8 or more words are caught, including
   reformatted text; a paraphrase is not. Today OpsMind only sends verbatim passages.
3. **False refusals from shared phrases** (measured above). The remedy is operational: keep
   documents that must not leave the machine in a separate index from any index used with a
   hosted model.
4. **The guard is built at start-up.** If another process re-indexes during a long `chat`
   session, L2 does not see new chunks until restart; L1 still checks every retrieved chunk.
   Concurrent re-indexing is audit finding F5.
5. **"Local" means `localhost` or a loopback IP.** A hosts-file entry mapping `localhost`
   elsewhere is not detected.
6. **The question and the system prompt are always sent.** Private data typed into a
   question is only caught if it repeats 8+ words of an indexed private passage.
7. **Moving the repository** makes every recorded source path stale: hosted use is refused
   until `opsmind index` is run again (fail closed, with that hint in the message).
8. **Refusals are tested only against a mocked provider.** The allowed path was confirmed
   against Groq on the PC; demonstrating a refusal against the real service would need a
   private document in the index, which is deliberately not done.

## 8. Proposal (not implemented): reproducible evaluation runs

Smallest change set, without touching the grader:

| Record | How | Where |
| --- | --- | --- |
| Exact code | Full commit SHA, `dirty` flag, SHA-256 of `git diff HEAD` and the list of untracked files under `src/`, `evals/`; print a warning when dirty | `cli.run_eval` run info |
| Benchmark version | `questions_sha256` (already there) plus `benchmark_id` (file name + hash); later a `version` header line in the question file | run info |
| Evaluator version | Constant `EVALUATOR_VERSION = "1"` in `evaluation/scoring.py`, bumped on any scoring change, **and** SHA-256 of `scoring.py` + `dataset.py` so an unbumped edit is still visible | run info |
| Index identity | Collection name, `INDEX_FORMAT`, chunk count, SHA-256 over sorted `(chunk_id, source_sha256, classification)` | new `ChromaVectorStore.fingerprint()`; run info |
| Prompt version | Full system prompt text (short) plus its SHA-256 (already there), and the hash of the passage template | run info |
| Model configuration | Backend, model, host, decoding (already there); Ollama model **digest** from `/api/show`; hosted reply's `model` and `system_fingerprint` if returned | generator → `Generation.settings`; run info |
| Retrieved passages | Per question: `chunk_id`, rank, score, `source_sha256`, classification | `QuestionResult.retrieved` in `results.jsonl` |
| Environment | Python and key library versions via `importlib.metadata`, until a lock file exists (F7) | run info |
| Egress policy | `outside_allowed_classifications`, whether passages left the machine | run info |

Tests: run info contains every field; a temporary git repository with an uncommitted edit
sets `dirty`; two runs over identical inputs give identical fingerprints, and editing a
document changes the index fingerprint.
