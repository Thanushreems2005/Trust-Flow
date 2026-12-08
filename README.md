# TrustFlow --- Graph-Enhanced Fraud Detection Using Behavioural Analytics

TrustFlow is a financial transaction analysis project for fraud and account-takeover detection. PaySim is the source data for Model A (recipient risk). `synthetic_ato` is the account-takeover dataset for Model B. Feature engineering has not been rebuilt yet.

The previous synthetic v1 pipeline was replaced by `synthetic_ato`. The v1 code and data were removed from the working tree; history and recovery details are in [docs/synthetic-v1-baseline.md](docs/synthetic-v1-baseline.md) and tag `synthetic-v1-baseline`.

Start with [docs/data-guide.md](docs/data-guide.md).

## Requirements

- Python 3.11+ (pandas 3.x requires it)
- pip

## Install

```bash
pip install -r requirements.txt
```

## Run order

Run these commands from the repository root, using your virtual environment's Python.

1. Download PaySim and place it at `data/raw/PS_20174392719_1491204439457_log.csv`.
   Source: [PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1).

2. Generate the normal histories and customer profiles.

   ```bash
   python -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir data/synthetic_ato --seed 2026
   ```

3. Validate the normal histories.

   ```bash
   python -m src.data.synthetic_ato.validate_normal_histories
   ```

4. Generate the ATO scenarios.

   ```bash
   python -m src.data.synthetic_ato.step02_generate_ato_scenarios --normal-input data/synthetic_ato/normal_account_histories.csv --output-dir data/synthetic_ato --seed 2026
   ```

5. Validate the ATO dataset.

   ```bash
   python -m src.data.synthetic_ato.validate_ato_dataset
   ```

6. Run ATO diagnostics.

   ```bash
   python -m src.data.synthetic_ato.diagnose_ato_dataset --input data/synthetic_ato/synthetic_ato_transactions.csv --verbose
   ```

## Folder map

| Path | Contents |
|---|---|
| `src/` | Current data-pipeline code under `src/data/paysim/` (Model A) and `src/data/synthetic_ato/` (Model B). |
| `data/` | Local datasets and generated outputs; ignored by Git. |
| `docs/` | Documentation. Start with `docs/data-guide.md`. |
| `tests/` | Unit tests. |

## Status

Data layer: validated and reproducible. `synthetic_ato` is the current Model B account-takeover dataset; seed 2026 passes A1-A14, seed 2027 passes all checks, and seed 2028 fails A8 only on `ato_low_and_slow` (accepted, recorded in the baseline). Synthetic v1 is retired. Feature engineering: not rebuilt yet.

## Tests

```bash
python -m unittest discover -s tests
```
