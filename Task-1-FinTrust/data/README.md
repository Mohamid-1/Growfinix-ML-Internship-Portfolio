# Data Directory

## `sample/synthetic_credit_demo.csv`

> ## SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA
>
> Every value in this file is computer-generated. There are no real people, accounts,
> or bureaus behind these rows. Do not present it as real credit data.

- **Rows:** 3,000 · **Columns:** 25 · **Default rate:** ≈ 22%
- **Generator:** `backend/app/ml/data_ingestion.py::generate_synthetic_credit_data`
- **Regenerate:** `python scripts/generate_demo_data.py --rows 3000 --seed 42`
- **Determinism:** identical seed → byte-identical output

### Schema

| Column | Meaning |
|---|---|
| `record_id` | pseudonymous reference (`SYN-000000`); never a predictor |
| `income` | synthetic monthly income |
| `monthly_debt` | synthetic recurring debt obligations |
| `credit_limit` | synthetic available revolving credit |
| `revolving_balance` | synthetic outstanding balance |
| `delinq_0` … `delinq_6` | synthetic repayment status, 0 = on time, higher = more severe, index 0 = most recent |
| `bill_amt_1` … `bill_amt_6` | synthetic monthly statement amounts |
| `pay_amt_1` … `pay_amt_6` | synthetic monthly payments |
| `target` | 1 = simulated default, 0 = repaid |

### Why synthetic data is the default

It makes the full pipeline demonstrable with **zero privacy exposure** and **zero
external dependencies** — no login, no API key, no download. It also gives a known
generative process, which is useful for teaching overfitting: the Random Forest's large
train→validation gap on this data is a real, reproducible lesson rather than a quirk.

### Limitation

Performance on this data reflects the generating formula. It is **not** evidence that
credit default is predictable to the same degree in the real world.

---

## Using real public data

See [`../docs/DATASET_CARD.md`](../docs/DATASET_CARD.md). In short: upload a licensed CSV
via **Dataset Studio**, or use the optional UCI credit-card dataset. Note that the UCI
dataset is credit-card delinquency data from Taiwan (2005) — not loan origination — and
its results do not generalise to loan default.

## Upload requirements

- UTF-8 CSV, ≤ 25 MB
- A binary target with 1 = default (`target`, `default`, `label`,
  `default.payment.next.month`, …)
- At least 50 rows, at least 3 minority-class examples

Uploaded files are parsed in memory; only the canonical numeric frame needed for training
is retained under `artifacts/logs/`. No raw personal data is stored or logged.

**Made by Mohamid Kasmani**
