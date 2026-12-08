# Next-event token prediction on the hospital DuckDB

Test whether a sequence of structured hospital observations predicts the next
recorded event. Use GOHOSP-CNU from `data/aggregated_fixed_union.db`, the
source of the [paired-view pilot](platonic-hospital.md), and use admissions
with observable sequences without requiring discharge status.

## Protocol

- Each token is an event family and a structured code. Use evolution
  status, bed origin, exam type, procedure code, recorded incidents, device
  type, specialist type and intervention type. Use the first seven days
  after admission. Order by the latest of event, creation and known update
  times. Screen for conflicting event IDs and collapse repeated observations
  of the same code at the same timestamp.
- At each timestamp with one distinct token, predict it from up to eight
  tokens at strictly earlier timestamps. Simultaneous records enter the
  history together in a canonical order. The first timestamp of each
  admission is history only.
- Select the first eligible admission per scoped patient. Partition by
  admission date into 70/15/15 chronological cohorts. Hold out entire days
  and embargo the seven days before each boundary so an earlier cohort's
  observation window ends before the next one begins.
- Fit a vocabulary of the 128 most frequent exact history or target codes
  from training timestamps, with one rare-code bucket per family.
  Report exact-target coverage in the test cohort. Compare copy-last, an
  add-one frequency model, interpolated bigram and trigram models, and a
  small causal GRU with an eight-token history. Select the GRU epoch by
  validation log loss using a fixed budget. Use seed 42 and CPU.
- Report top-1 accuracy, top-5 accuracy, log loss and perplexity on the
  chronological holdout. Also report top-1 on exact known targets and on
  contexts where the next token differs from the final history token.
  The primary comparison is held-out log loss against the trigram.

This is a retrospective forecast of **recorded events**. A recorded event
can reflect clinical activity, documentation timing or workflow. The
timestamp screening uses the record versions present in the snapshot.
Admissions near the snapshot end can have less than seven days of follow-up.
Only observed successors enter scoring.

## Results

```sh
python -m examples.hospital_next_token --db data/aggregated_fixed_union.db
python -m pytest tests/test_hospital_next_token.py -q
```

The chronological holdout covered 22,176 admissions from February 2024
through March 2026 and 103,265 scored next-event targets. Of those targets,
89,835 (87.0%) were exact codes in the training vocabulary and 93,037
(90.1%) changed from the final history token. The training set contained
368,535 targets. The validation set selected the fourth GRU epoch.

| Model | Top-1 | Top-5 | Perplexity ↓ | Top-1 on changed tokens |
| --- | ---: | ---: | ---: | ---: |
| Copy last | 9.90% | — | — | 0.00% |
| Unigram | 19.74% | 42.53% | 39.06 | 21.66% |
| Bigram | 26.97% | 62.24% | 23.36 | 27.72% |
| Trigram | 30.77% | 70.64% | 17.19 | 29.15% |
| GRU | **33.71%** | **71.65%** | **13.64** | **34.40%** |

The GRU reduced held-out log loss from 2.844 to 2.613 and perplexity by
20.6% relative to the trigram. On exact codes its top-1 accuracy was 37.44%,
compared with 32.61% for the trigram. The comparison varies both history
length and model architecture. The score describes one source, one
chronological cohort and one predeclared training seed. See the
[aggregate run output](benchmarks/hospital-next-token.json).

## Matched GRU history experiment

Train the same GRU twice per seed on the original vocabulary, admissions,
chronological splits and targets. Keep the model, initialization seed,
minibatch order, optimizer, four-epoch budget and validation selection rule
fixed. In one arm, replace the six older history slots with padding. In the
other arm, retain all eight slots. Run seeds 42, 43 and 44.

The primary measure is paired test log loss over all targets. Also measure
the effect on targets with at least three earlier tokens, where the encoder
inputs can differ. As a separate inference-time check, reverse only the
older observed tokens in the eight-token model while preserving padding
and the two most recent tokens. Score that change on the same examples
where reversal changes the input. This measures sensitivity to older token
order and recency under the perturbation. The seeds share one holdout, so
variation across these runs reflects training variability.

```sh
python -m examples.hospital_history_ablation --db data/aggregated_fixed_union.db
```

Across seeds 42, 43 and 44 on `GOHOSP-CNU` (103,265 held-out targets; 63,982 with
at least three earlier tokens; 49,487 with reorderable older context), the
eight-token GRU beat the two-token GRU on every seed (`mean_test_log_loss_gain =
0.1454`, sample SD `0.0107`, `consistently_improved_log_loss = true`). See
[hospital-history-ablation.json](benchmarks/hospital-history-ablation.json).

| Seed | 2-tok log loss | 8-tok log loss | Gain | 2-tok PPL (≥3 hist) | 8-tok PPL (≥3 hist) | Reorderable PPL (obs → rev) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 2.7465 | 2.6132 | 0.1333 | 10.13 | 8.41 | 8.46 → 10.58 |
| 43 | 2.7533 | 2.6040 | 0.1493 | 10.12 | 8.21 | 8.29 → 9.97 |
| 44 | 2.7199 | 2.5663 | 0.1537 | 10.10 | 8.06 | 8.14 → 10.35 |
| Mean | **2.7399** | **2.5945** | **0.1454** | **10.12** | **8.23** | **8.30 → 10.30** |

Reversing only the older observed prefix while preserving the two most recent
tokens degraded held-out perplexity on reorderable contexts from 8.30 to 10.30 on
average, confirming that the eight-token model relies on both longer history and
older-token order rather than only the last two events.
