# Evaluation questions

`questions.jsonl` holds one question per line, scored by `opsmind eval`.

| Field | Meaning |
| --- | --- |
| `id` | Unique name, e.g. `leave-001`. |
| `question` | Asked exactly as written. |
| `answerable` | `true` if the documents answer it; `false` if the right reply is the "not covered" sentence. |
| `expected_sections` | Sections that hold the answer; used to check retrieval. May be empty. |
| `required_facts` | Facts the answer must state. Each has a `name` and `all_of`: regular expressions that must **all** match (case-insensitive). |
| `forbidden` | Claims the answer must not make, written the same way. |
| `reference_answer` | A correct answer, for people. A test checks that it passes its own patterns. |
| `split` | `development` (used while building) or `held_out` (kept aside for a final, fair check). |
| `kind` | Free label, e.g. `factual`, `reasoning`, `explicit_missing_information`. |

What `opsmind eval` reports:

- **Correct behaviour**: answerable questions get an `answered` status; unanswerable ones are refused.
- **Required facts** found, next to the same check on the top passage alone (the no-LLM baseline).
- **Forbidden claims** made.
- **Supported citations**: a cited source counts as supporting a sentence when at least half of
  the sentence's content words appear in it. This catches citing an unrelated passage, not every
  subtle error.
- **Retrieval**: whether the expected section was the first passage, or among those given.
- **Time** per question.

The checks are simple word patterns. They can miss a correct answer worded differently, so read
the failures in `artifacts/evals/<time>/results.jsonl` before drawing conclusions. All questions
so far come from one synthetic document; results on them are not evidence of general quality.
