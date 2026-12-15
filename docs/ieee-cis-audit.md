# IEEE-CIS Data Audit (Round I1)

**Purpose.** Audit the IEEE-CIS training files before any IEEE-CIS modelling.

**Inputs.** `data/external/ieee_cis/train_transaction.csv` and `data/external/ieee_cis/train_identity.csv` (training files only).

**Outputs.** This Markdown report plus in-memory audit dictionaries returned by `run_audit`.

**How to run.** `python -m src.data.ieee_cis.audit_ieee_cis`

**Used by.** The Round I1 data audit, `docs/ieee-cis-validation-spec.md`, and later IEEE-CIS validation work.

Frozen input audit for the IEEE-CIS Fraud Detection training files. No model was trained in this round. The competition test files have no labels and were not used.

## 1. Files and hashes

| File | SHA-256 | Rows | Columns | Bytes |
|---|---|---|---|---|
| data/external/ieee_cis/train_transaction.csv | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` | 590,540 | 394 | 683,351,067 |
| data/external/ieee_cis/train_identity.csv | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` | 144,233 | 41 | 26,529,680 |

`data/` is ignored by `.gitignore` (line 49, `/data/`), and `git check-ignore` confirms both CSVs are ignored, so the raw files are never committed.

## 2. Identity join coverage

- Transactions with an identity row: 144,233 of 590,540 (24.42%).

## 3. Fraud and time facts

- Overall fraud rate: 20,663 of 590,540 rows (3.50%).
- Do-nothing accuracy overall: 96.50%.
- Duplicated TransactionID values after the first occurrence: 0.
- TransactionDT minimum: 86400 seconds (1.0000 days from the unknown origin).
- TransactionDT maximum: 15811131 seconds (182.9992 days from the unknown origin).
- Observed time span: 181.9992 days.

TransactionDT has no documented calendar origin in the training files. All day values are therefore offsets from the minimum, an assumption.

## 4. Missingness by column group

### Transaction file

| Group | Columns | Missing cells | Total cells | Missing share |
|---|---|---|---|---|
| TransactionAmt | 1 | 0 | 590,540 | 0.00% |
| ProductCD | 1 | 0 | 590,540 | 0.00% |
| card1-6 | 6 | 17,905 | 3,543,240 | 0.51% |
| addr1-2 | 2 | 131,412 | 1,181,080 | 11.13% |
| dist | 2 | 905,184 | 1,181,080 | 76.64% |
| P_/R_emaildomain | 2 | 547,705 | 1,181,080 | 46.37% |
| C1-C14 | 14 | 0 | 8,267,560 | 0.00% |
| D1-D15 | 15 | 5,151,097 | 8,858,100 | 58.15% |
| M1-M9 | 9 | 2,653,355 | 5,314,860 | 49.92% |
| V1-V339 | 339 | 86,160,028 | 200,193,060 | 43.04% |

### Identity file

| Group | Columns | Missing cells | Total cells | Missing share |
|---|---|---|---|---|
| identity columns | 40 | 2,104,107 | 5,769,320 | 36.47% |

## 5. Fraud rate by ProductCD

| ProductCD | Rows | Fraud count | Fraud rate |
|---|---|---|---|
| W | 439,670 | 8,969 | 2.04% |
| C | 68,519 | 8,008 | 11.69% |
| R | 37,699 | 1,426 | 3.78% |
| H | 33,024 | 1,574 | 4.77% |
| S | 11,628 | 686 | 5.90% |

## 6. Fraud rate by week of TransactionDT

Weeks are seven-day blocks anchored at the minimum TransactionDT, which is an assumption because the origin is undocumented.

| Week | Start day | End day | Rows | Fraud count | Fraud rate |
|---|---|---|---|---|---|
| 0 | 1.00 | 8.00 | 27,596 | 804 | 2.91% |
| 1 | 8.00 | 15.00 | 28,463 | 717 | 2.52% |
| 2 | 15.00 | 22.00 | 35,701 | 869 | 2.43% |
| 3 | 22.00 | 29.00 | 34,906 | 724 | 2.07% |
| 4 | 29.00 | 36.00 | 24,539 | 889 | 3.62% |
| 5 | 36.00 | 43.00 | 20,919 | 803 | 3.84% |
| 6 | 43.00 | 50.00 | 20,564 | 823 | 4.00% |
| 7 | 50.00 | 57.00 | 19,761 | 862 | 4.36% |
| 8 | 57.00 | 64.00 | 21,432 | 927 | 4.33% |
| 9 | 64.00 | 71.00 | 22,534 | 996 | 4.42% |
| 10 | 71.00 | 78.00 | 20,953 | 880 | 4.20% |
| 11 | 78.00 | 85.00 | 20,175 | 676 | 3.35% |
| 12 | 85.00 | 92.00 | 22,391 | 912 | 4.07% |
| 13 | 92.00 | 99.00 | 27,429 | 884 | 3.22% |
| 14 | 99.00 | 106.00 | 21,269 | 718 | 3.38% |
| 15 | 106.00 | 113.00 | 20,891 | 866 | 4.15% |
| 16 | 113.00 | 120.00 | 21,078 | 1,069 | 5.07% |
| 17 | 120.00 | 127.00 | 23,575 | 833 | 3.53% |
| 18 | 127.00 | 134.00 | 19,258 | 727 | 3.78% |
| 19 | 134.00 | 141.00 | 18,572 | 611 | 3.29% |
| 20 | 141.00 | 148.00 | 18,549 | 639 | 3.44% |
| 21 | 148.00 | 155.00 | 21,443 | 660 | 3.08% |
| 22 | 155.00 | 162.00 | 19,811 | 565 | 2.85% |
| 23 | 162.00 | 169.00 | 21,038 | 729 | 3.47% |
| 24 | 169.00 | 176.00 | 19,941 | 733 | 3.68% |
| 25 | 176.00 | 183.00 | 17,752 | 747 | 4.21% |

## 7. Time split proposal

The split uses the observed TransactionDT span, not random rows.

- Exact TransactionDT cut point 1 (end of train): 11,093,712 (128.3994 days).
- Exact TransactionDT cut point 2 (end of validation): 13,452,421 (155.6993 days).
- Train window: 86,400 <= TransactionDT <= 11,093,712.
- Validation window: 11,093,712 < TransactionDT <= 13,452,421.
- Test window: TransactionDT > 13,452,421.

| Window | Rows | Fraud count | Fraud rate | Do-nothing accuracy |
|---|---|---|---|---|
| train | 438,125 | 15,364 | 3.51% | 96.49% |
| validation | 75,560 | 2,617 | 3.46% | 96.54% |
| test | 76,855 | 2,682 | 3.49% | 96.51% |

The test window is touched once, later, behind a guard equivalent to the existing PaySim/ATO final-run guard. This round only defines the cut points and never scores the test window.

## 8. Entity proxy coverage (history coverage only)

Candidates were compared only by history coverage. Labels and fraud performance were not used.

| Candidate | Key columns | Unique keys | Mean tx/key | Median tx/key | Max group share | Rows with >=5 earlier | Test keys | Test keys seen in train |
|---|---|---|---|---|---|---|---|---|
| A | card1\|card2\|card3\|card4\|card5\|card6 | 13,691 | 42.33 | 4.0 | 2.44% | 92.01% | 5,871 | 88.72% |
| B | card1\|card2\|card3\|card4\|card5\|card6\|addr1 | 38,185 | 13.48 | 2.0 | 1.14% | 79.47% | 12,073 | 80.68% |
| C | card1 | 13,553 | 43.57 | 4.0 | 2.53% | 92.23% | 6,006 | 89.01% |

Selection guard: reject a candidate with fewer than 100 unique keys or a largest group above 5.00% of keyed rows. These thresholds are an assumption because the brief gives no numeric cutoff.

Chosen proxy: **C**. This key is a PROXY for a customer, not ground truth. IEEE-CIS contains no user identifier.

## 9. Notes and assumptions

- TransactionDT is treated as seconds from an unspecified origin; day values are offsets from the minimum. assumption.
- Week buckets are seven-day blocks anchored at the minimum TransactionDT. assumption.
- Rows with a missing card or address component are excluded from that candidate's key coverage, because an incomplete key cannot be grouped. The `rows with >=5 earlier` share is calculated over rows that have a complete key.
- Mean and median transactions per key use complete-key rows only.
- Identity coverage uses TransactionID from both training files.
- The maximum-group guard and minimum unique-key threshold are assumptions.
- No feature code, model training, resampling, or test-window scoring was performed in this round.

## 10. R_emaildomain coverage (I1b amendment)

This section was added during Round I1b from a read-only scan of `R_emaildomain` and `TransactionDT`. No model was trained and no test-window scoring was performed.

| Scope | Rows | Non-null | Missing | Non-null share |
|---|---:|---:|---:|---:|
| Overall | 590,540 | 137,291 | 453,249 | 23.25% |
| Train | 438,125 | 107,363 | 330,762 | 24.51% |
| Validation | 75,560 | 13,232 | 62,328 | 17.51% |
| Test | 76,855 | 16,696 | 60,159 | 21.72% |

These shares are the usable M4 coverage for the `R_emaildomain`-only graph mapping in the amended validation specification.
