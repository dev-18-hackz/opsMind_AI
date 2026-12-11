# Hand labels for the meaning check (audit §4-E)

The meaning check (NLI) marks every answer sentence `confirmed`, `not_confirmed` or
`contradicted`. These files measure how often it is right, against labels written by people
who cannot see its verdict.

| File | What it is |
| --- | --- |
| `sentences_2026-12-09.jsonl` | 150 distinct sentences the check judged in the Step 30 (qwen2.5:3b) and Step 32 (qwen3.8-27b) runs, each with its question, whole answer and the 3 passages the model was given. No verdicts, scores, citations, run or model (citations would reveal the verdict). Shuffled with a fixed seed. |
| `build_items.py` | Rebuilds that file from the saved runs (retrieval is re-run; same documents and pinned model). |
| `labels_<name>.csv` | One labeller's labels: `item, labeller, correct, grounded, note`. |
| `score_labels.py` | Looks the verdicts up in the runs and prints confusion matrices, rates with 95% intervals, per split and per model, and agreement between two labellers. |

Each sentence gets two labels, each `yes`, `partly`, `no` or `unsure`:

- **correct**: is the sentence true under the policies?
- **grounded**: do the passages the model was given back it up (plus the facts in the
  question)?

`partly` and `no` count as a problem the check should flag; `unsure` is left out and counted.
A sentence that is only right together with the next sentence is `partly`.

Commands (repo root):

```text
python evals/labelling/build_items.py evals/labelling/sentences_2026-12-09.jsonl artifacts/evals/20261208T194127Z artifacts/evals/20261208T195521Z artifacts/evals/20261208T221933Z artifacts/evals/20261208T222240Z
python evals/labelling/score_labels.py evals/labelling/labels_tushar.csv -- artifacts/evals/20261208T194127Z artifacts/evals/20261208T195521Z artifacts/evals/20261208T221933Z artifacts/evals/20261208T222240Z
```

The development questions' sentences are for choosing any change to the check; the
validation questions' sentences are for checking it afterwards. The check's thresholds were
chosen in Step 30 on answers that included validation questions, so these numbers describe
the current check; they are not an unseen test.
