# Sentence check: warnings switched off, two cheap fixes tested (audit §4-B, §4-E)

Date: 2026-12-21. Measured in the sandbox on the 150 hand-labelled sentences
(`evals/labelling/`, Step 30 and Step 32 runs). Nothing was re-generated; the NLI model and
thresholds are the product's.

## Decision

`OPSMIND_SHOW_CHECK_WARNINGS` (new, default **false**): `opsmind ask` and `chat` no longer
print the check's "! Not confirmed" / "!! Contradicts the policy text" lines, and every
checked answer shows one neutral status ("compare it with the policy text shown") instead of
"every sentence is confirmed" or a warning, since both are the check's claims. The check
still runs (OpsMind still cites only confirmed sentences) and every eval still records its
verdicts, so it can be measured and switched back on.

Why: against the hand labels most warnings were false alarms (2026-12-11: 25-43% of
warnings right, 16% of fine sentences flagged). Turn it back on only when a variant reaches
a precision bar agreed beforehand (proposed: at least 2 of every 3 warnings real) on the
development sentences and holds on the validation sentences.

## The variants tested

Chosen on development sentences (89), checked on validation sentences (61). The current
check, recomputed, reproduces all 150 logged verdicts.

| Variant | Development: warnings, right (Claude "backed") | Validation: warnings, right |
| --- | --- | --- |
| Current check | 17, 2 right | 11, 6 right |
| 2. Only the passage most like the sentence may "contradict" | 17, 2 right (2 "contradicts" become "not confirmed"; one of them was a real error) | 11, 6 right |
| 3a. Also accept the sentence together with the next one | 15, 2 right | 9, 5 right |
| 3b. ... with the previous one | 15, 2 right | 11, 6 right |
| 3c. ... with either | 13, 2 right | 9, 5 right (one real warning lost) |
| All three passages joined | 12, 2 right | 10, 6 right |

Against Tushar's labels ("true and right for this question") the picture is the same:
development 6 of 17 warnings right with the current check, 6 of 13 with 3c.

Neither cheap fix comes near the bar: 3c removes 4 false alarms on development but at best
2 of 13 warnings are right there, and on validation it also drops a real warning. Not
adopted. Small numbers (6 and 13 problem sentences per split): differences of one or two
sentences are noise.

## What the errors are (Claude's labels, current check)

False alarms (20): sentences that apply a rule to the asker's facts ("Since your claim is
EUR 1,500 ...", "Berlin is not one of the cities ...", "Since you joined in July ...",
"the flight is 12 hours, so it meets the length requirement"); negations and paraphrases
("not deducted" against "separate from this allowance", contradiction 0.81); bare "No, ..."
conclusions; a sentence correct only with the next one (leave-015, contradiction 1.00).

Misses (11): wrong reasoning stated in the passage's own words, which the model entails:
the gift card refused "because the maximum is EUR 50" (the real rule bans gift cards);
"economy, since premium economy is not specified" for a 7-hour flight; "any excess would
expire on 31 March"; "lunch with an official would be prohibited" (written approval
allows it).

So the check judges whether a sentence repeats a passage, not whether it reasons correctly
from it, and most real errors are reasoning errors. A related open issue: OpsMind adds a
citation to every confirmed sentence, so the wrong gift-card reason is shown with [S1].

## Not done

- Option 4 (exact checks for numbers, durations and negation next to the NLI model) would
  target most false alarms above and two misses (trv-004); larger work, not started.
- Whether citations should be attached when the check is unreliable.

## Reproduce

```text
python evals/analysis/check_variants_pairs.py . artifacts/check_pairs.json   # about 2.5 min on CPU
python evals/analysis/check_variants_compare.py artifacts/check_pairs.json
```
