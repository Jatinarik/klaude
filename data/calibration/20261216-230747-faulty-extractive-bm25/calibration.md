# Judge calibration: run 20261216-230747-faulty-extractive-bm25

> Research/evaluation tool — not for clinical diagnosis.

Judges: lexical-v2. Claims where judges disagreed (uncertainty flags): 0.

## Against the rule engine (84 claims)

Ground truth for risk numbers, inheritance modes and pedigrees only; it says nothing about how judges do on other claim types.

| judge | n | accuracy | kappa |
|---|---|---|---|
| lexical-v2 | 84 | 0.238 | 0.178 |

Confusion for lexical-v2 (rows: reference, columns: judge):

| | supported | contradicted | unsupported |
|---|---|---|---|
| supported | 17 | 0 | 2 |
| contradicted | 0 | 3 | 62 |
| unsupported | 0 | 0 | 0 |

## Against human labels

No human labels yet. Export a sheet with `klaude calibrate export`, have a person with genetics training fill in `human_verdict` for at least 50 items, then run `klaude calibrate score --labels <file>`.

## Judge vs judge

Agreement between judges (consistency, not correctness).

_Only one judge was used in this run._
