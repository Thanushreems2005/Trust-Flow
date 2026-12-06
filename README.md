# TrustFlow --- Graph-Enhanced Fraud Detection Using Behavioural Analytics

TrustFlow is a financial transaction analysis project for fraud and account-takeover detection. The current data layer covers PaySim analysis and a reproducible synthetic ATO dataset. Feature engineering has not been rebuilt yet.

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

2. Generate the normal histories.

   ```bash
   python -m src.data.synthetic.step01_generate_normal_histories
   ```

3. Validate the normal histories.

   ```bash
   python -m src.data.synthetic.validate_normal_histories
   ```

4. Generate the ATO scenarios.

   ```bash
   python -m src.data.synthetic.step02_generate_ato_scenarios
   ```

5. Validate the ATO dataset.

   ```bash
   python -m src.data.synthetic.validate_ato_dataset
   ```

6. Run ATO diagnostics.

   ```bash
   python -m src.data.synthetic.diagnose_ato_dataset
   ```

## Folder map

| Path | Contents |
|---|---|
| `src/` | Current data-pipeline code under `src/data/paysim/` and `src/data/synthetic/`. |
| `data/` | Local datasets and generated outputs; ignored by Git. |
| `docs/` | Documentation. Start with `docs/data-guide.md`. |
| `tests/` | Unit tests. |

## Status

Data layer: validated and reproducible. Synthetic v1 is a baseline with known weaknesses (see docs/data-guide.md section 8). Synthetic v2 is planned. Feature engineering: not rebuilt yet.

## Tests

```bash
python -m unittest discover -s tests
```
