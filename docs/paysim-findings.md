# PaySim temporal findings

This note summarizes the full-data temporal investigation in
`data/processed/temporal_investigation/`. It is a data-quality and
feature-planning note, not a model result.

All figures below cover the complete PaySim file:

- 6,362,620 transactions
- 743 hourly steps, from step 1 to step 743
- 8,213 fraud-labelled transactions, or 0.1291% of all transactions

The investigation compared sender and recipient behaviour using only
strictly earlier steps. Transactions in the current step were not used
as history.

## What the data looks like

- There are 9,073,900 unique accounts.
- 6,353,307 accounts appear at least once as a sender.
- 2,722,362 accounts appear at least once as a recipient.
- Only 1,769 accounts appear in both roles.

Most senders are one-time accounts:

- 6,344,009 of 6,353,307 senders, or 99.85%, send only one transaction.
- 9,298 senders make more than one transaction.
- 9,251 senders appear in more than one step and therefore have any
  strictly earlier sender history.
- No sender has more than 3 transactions or appears in more than 3
  active steps.
- The average sender has about 1.0015 transactions.

Recipients repeat much more often:

- 2,262,704 of 2,722,362 recipients, or 83.12%, receive only one
  transaction.
- 459,658 recipients receive more than one transaction.
- 458,561 recipients appear in more than one step and have prior
  recipient history.
- One recipient receives as many as 113 transactions across 49 steps.
- One recipient has as many as 112 previous unique senders.
- The average recipient has about 2.34 transactions.

## How often is past behaviour available?

| History type | Transactions with history | Coverage | Missing |
|---|---:|---:|---:|
| Sender history | 9,266 | 0.1456% | 99.8544% |
| Recipient history | 3,592,717 | 56.4660% | 43.5340% |
| Both histories | 5,276 | 0.0829% | 99.9171% |

Sender history is almost never available. This follows from the large
number of one-time senders. Recipient history is available for just
over half of all transactions, which fits the repeat use of recipient
accounts such as merchants. Having both histories is rare.

## Fraud compared with legitimate transactions

The comparison is descriptive. It does not show that any feature
causes fraud.

| Measure | Fraud | Legitimate |
|---|---:|---:|
| Transactions | 8,213 | 6,354,407 |
| Sender history coverage | 0.2192% | 0.1455% |
| Recipient history coverage | 36.7344% | 56.4915% |
| Average sender previous count | 0.0022 | 0.0015 |
| Average sender previous total amount | 288.61 | 259.43 |
| Average sender previous average amount | 288.61 | 259.12 |
| Average recipient previous count | 2.6877 | 5.0301 |
| Average recipient previous total amount | 703,473.09 | 1,334,175.93 |
| Average recipient previous average amount | 82,286.11 | 141,238.09 |
| Average recipient previous unique senders | 2.6877 | 5.0301 |

Fraud-labelled transactions have slightly more sender history than
legitimate transactions, but both rates are tiny. The sender averages
are close to zero because almost every sender is new.

The clearer difference is on the recipient side. Fraud transactions
are less likely to reach a recipient that has been seen before:
36.73% have recipient history, compared with 56.49% for legitimate
transactions. When fraud does reach a known recipient, that recipient
has fewer previous transactions, a lower previous amount, and fewer
previous senders than a typical legitimate recipient.

This is consistent with fraud more often going to new or lightly used
destinations, but it is only a pattern in this dataset. It should not
be treated as a causal rule.

## Time patterns

- The busiest step is step 19, with 51,352 transactions and 11 fraud
  transactions.
- The step with the most fraud transactions is step 212, with 34,047
  transactions and 40 fraud transactions.
- 320 steps show a 100% fraud rate, but every one of those steps has
  30 or fewer transactions. The final step, step 743, has 8
  transactions and all 8 are fraud-labelled. These small, late steps
  are too small to support strong conclusions.

The high fraud rates in sparse steps should not be compared directly
with the overall rate of 0.1291%.

## What this means for feature work

1. Do not rely on sender history alone. It is missing for 99.85% of
   transactions. A missing-history indicator is still useful, but the
   history values themselves will be zero for almost every row.
2. Recipient history is the more useful historical signal. It covers
   56.47% of transactions. Missing recipient history should be kept as
   meaning "new or unseen recipient", not silently replaced by an
   ordinary zero.
3. Keep the strict time rule. History must use only earlier steps.
   `full_temporal_investigation.py` does this with earlier-row window
   calculations. Do not use same-step or future transactions.
4. Do not use whole-dataset graph features as model inputs. Degrees,
   amounts, and connection counts built over all 743 steps include
   future activity and are not point-in-time features.
5. Drop label-derived fields before modelling. This includes
   `fraud_count`, `fraud_transactions`, and `fraud_percentage` in the
   temporal outputs, and all `fraud_*` account columns in the graph
   outputs.
6. Use a time-based train/test split by step when modelling starts.
   Random row splits would let later behaviour leak into earlier
   training rows.
7. Use precision, recall, and PR-AUC rather than accuracy. Fraud is
   only 0.1291% of the data, so accuracy alone would be misleading.

## Source files

- `data/processed/temporal_investigation/feature_coverage.csv`
- `data/processed/temporal_investigation/fraud_history_comparison.csv`
- `data/processed/temporal_investigation/sender_history_overview.csv`
- `data/processed/temporal_investigation/recipient_history_overview.csv`
- `data/processed/temporal_investigation/step_temporal_metrics.csv`
- `data/processed/graph_summary.txt`
