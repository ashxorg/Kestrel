# Bank Transaction Anomaly & Control-Testing Engine

**Automated compliance control testing that combines DuckDB SQL control rules with an unsupervised Isolation Forest into one 0–100 risk-triage score, then serves the results in an executive audit dashboard.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20window%20functions-FFF000?logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-32%20passing-2ea44f)

Everything runs 100% locally. No API keys, no cloud services, and the results are fully reproducible (`seed=42`).

---

## Problem Statement

Banks test their transaction-monitoring controls with static, threshold-based rules: velocity limits, large-amount triggers and structuring detection under the $10k CTR/LCTR reporting line. These rules are auditable and regulator-friendly, but they cause two problems:

1. **Alert fatigue.** Every rule hit lands in the same manual review queue. A large share are false positives (a commuter tapping transit four times in eight minutes, or a customer making one large purchase), and analysts spend hours closing them.
2. **Blind spots.** Behaviour that breaks no single threshold slips through. One example is an account-takeover payment made at 3 a.m. from an offshore jurisdiction, through a channel the customer has never used, for only 2x their normal spend.

This project builds the **automated control-testing workflow** that a Controls Testing / AI & Automation team would run. Static SQL controls are kept as the auditable baseline. An unsupervised anomaly detector is layered on top, and both signals are fused into a single **risk-triage score**, so analysts work the riskiest exceptions first. Each step is benchmarked against labelled ground truth.

---

## Key Results

Results from `./run.sh` on a 50,000-transaction, 1,000-account, 30-day synthetic ledger with **1,258 injected anomalies (2.52%)**. Numbers are copied from `data/metrics.json`.

| Approach | Precision | Recall | F1 | Cases flagged | False positives |
|---|---:|---:|---:|---:|---:|
| Static SQL Rules | 0.766 | 0.782 | 0.774 | 1,284 | 300 |
| Isolation Forest only | 0.655 | 0.651 | 0.653 | 1,250 | 431 |
| **Combined Triage (Critical + High)** | **0.940** | **0.796** | **0.862** | **1,066** | **64** |

| Operational impact | Value |
|---|---|
| High-priority review queue | **1,284 → 1,066 cases (17.0% smaller)** |
| False-positive reviews | **300 → 64 (78.7% fewer)** |
| Precision lift vs. static rules | **+17.4 pts** (0.766 → 0.940) |
| Est. analyst hours saved | **18.2 h per 30-day cycle (~218 h / year)** at 5 min per case |
| Critical-tier precision | **100%** (254 of 254 Critical cases are true anomalies) |
| Exceptions captured at Medium tier or above | **98.7%** of all injected anomalies |

**Recall by injected anomaly type.** Rules and ML each cover different gaps:

| Anomaly type | n | Static Rules | Isolation Forest | Combined Triage |
|---|---:|---:|---:|---:|
| Structuring (3+ txns of $9,000–$9,999 / 24h) | 235 | 100.0% | 100.0% | 100.0% |
| Velocity spike (4+ txns / 10 min) | 423 | 100.0% | 75.2% | 76.6% |
| Amount outlier (3x–8x baseline) | 340 | 94.1% | 1.8% | 55.3% |
| **Subtle foreign / channel takeover** | 260 | **2.3%** | **100.0%** | **98.1%** |

> **Reading the results.** Static rules miss almost all of the subtle account-takeover pattern (2.3% recall), while the Isolation Forest catches all of it. Combined triage keeps the deterministic controls as the backbone. It promotes ML-only exceptions and demotes weak rule hits, for example amounts that barely clear 3x or benign transit-tap bursts. As a result, 271 of the 300 static-rule false positives are routed to the Medium (standard) queue instead of the priority queue. The amount-outlier and velocity cases that are not in Critical/High mostly sit in Medium, where they are still reviewed, just not first.

### Dashboard

<!-- Replace with real screenshots after running `streamlit run app.py` -->
![Executive Overview: KPI strip, amount vs ML score scatter, exceptions by control rule, benchmark](docs/screenshots/executive_overview.png)
![Audit Exception Queue: filterable triage queue with plain-English audit rationale and CSV export](docs/screenshots/exception_queue.png)

---

## Architecture

```
 ┌──────────────────────┐   ┌───────────────────────────┐   ┌──────────────────────────────┐
 │ 1. generate_data.py  │   │ 2. rules.py  (DuckDB SQL) │   │ 3. model.py (scikit-learn)   │
 │ 50k txns, 1k accts,  │──▶│ CTEs + window functions   │──▶│ feature engineering (SQL)    │
 │ 30 days, seed=42     │   │ • velocity  (10-min RANGE)│   │ Isolation Forest → 0–100     │
 │ + labelled anomalies │   │ • amount    (30-day AVG)  │   │ rule severity → 0–100        │
 └──────────────────────┘   │ • structuring (24h RANGE) │   │ triage score + risk tier     │
                            └───────────────────────────┘   │ audit rationale + benchmark  │
                                                            └──────────────┬───────────────┘
                                                                           ▼
                         ┌────────────────────────────┐      data/scored_transactions.parquet
                         │ app.py  (Streamlit+Plotly) │◀──── data/metrics.json
                         │ executive audit dashboard  │
                         └────────────────────────────┘
                 src/pipeline.py orchestrates 1 → 2 → 3;  run.sh adds tests + summary
```

### 1. Synthetic data with ground truth (`src/generate_data.py`)
The ledger covers retail (92%) and small-business (8%) accounts. Each account has its own spend baseline, channel mix, home country (CA/US), daily rhythm, and travel behaviour (15% of customers are travellers). Four labelled anomaly families are injected. Benign noise is included on purpose so the rules are not trivially perfect: transit-tap bursts, business invoices near $10k, one-off foreign online purchases, and genuine travel.

### 2. SQL control rules (`src/rules.py`)
Timestamps are cast to epoch seconds so each control can be expressed as a `RANGE BETWEEN n PRECEDING` window per account:

```sql
-- Trailing count closes a 10-minute window at each transaction ...
COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch
               RANGE BETWEEN 599 PRECEDING AND CURRENT ROW)            AS txns_trailing_10m
-- ... and a forward-looking MAX flags *every* member of the burst, not just the last one
MAX(txns_trailing_10m) OVER (PARTITION BY account_id ORDER BY ts_epoch
               RANGE BETWEEN CURRENT ROW AND 599 FOLLOWING)            AS velocity_peak_10m
```

| Control | Logic |
|---|---|
| `rule_velocity_spike` | 4+ transactions from one account inside any 10-minute window |
| `rule_amount_outlier` | amount > 3x the account's trailing 30-day average of **prior** transactions, with at least 5 prior transactions as a baseline |
| `rule_structuring` | 3+ transactions of $9,000–$9,999.99 inside any 24-hour window (configurable to 2+) |

Outputs: `rule_flag` (0/1), `rule_count` (0–3), `rules_triggered`, plus diagnostic window columns.

### 3. ML anomaly detection and triage (`src/model.py`)
- **Features** (computed with DuckDB window functions): `amount`, `log_amount`, `ratio_to_account_avg`, `txns_last_24h`, `txns_last_10m`, `is_foreign`, `is_near_10k`. Four behavioural context features are added on top: `txns_window_10m`, `is_off_hours`, `channel_rarity` and `foreign_rarity`.
- **Isolation Forest:** `IsolationForest(contamination=0.025, n_estimators=300, random_state=42)`. Raw scores are min-max normalised to a 0–100 `ml_anomaly_score`.
- **Rule severity (0–100)** scales with the size of the breach. Structuring starts at 85, velocity at 55 (+10 per extra transaction), and amount outliers at 50 (+15 per 1x above the 3x multiple). Each additional control that fires adds 10.
- **Triage score:**
  - if a control fired: `0.70 × rule severity + 0.30 × ML score`
  - if no control fired: `0.90 × ML score` (ML-only escalation, discounted because no deterministic control triggered)
- **Risk tiers:** Critical ≥ 85, High ≥ 65, Medium ≥ 40, Low < 40. The **priority queue** is Critical + High.
- **Audit rationale:** each exception gets a plain-English `audit_reason` that an auditor can paste into a case file, for example:
  > *HIGH (triage 69/100). No static control fired; escalated by ML - ML anomaly score 76/100 driven by rare foreign activity (SC), off-hours timing (01:25), 2.9x typical spend. Action: Priority analyst review; contact customer to verify activity.*

### 4. Executive dashboard (`app.py`)
- **Sidebar filters:** risk tier, control rule triggered (including ML-only escalations), minimum triage score, foreign-only toggle, and account ID search.
- **KPI strip:** total transactions, flagged exceptions, Critical/High queue, precision/recall, and estimated analyst hours saved.
- **Executive Overview:** amount vs ML-score scatter plot coloured by tier, exceptions by control rule (confirmed vs false positive), and a Rules vs ML vs Combined benchmark with recall by anomaly type.
- **Audit Exception Queue:** a sortable, filterable queue with audit rationale and one-click CSV export.
- If the data files are missing, the dashboard shows a message telling the user to run `./run.sh`.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| SQL engine | DuckDB (CTEs, `RANGE` window frames, `COUNT/AVG/SUM/MAX/MEDIAN OVER`) |
| Data | pandas, NumPy, PyArrow (Parquet) |
| Machine learning | scikit-learn (`IsolationForest`, precision / recall / F1) |
| Visualisation | Streamlit, Plotly |
| Testing | pytest (32 tests) |
| Automation | Bash runner (`run.sh`) |

---

## How to Run

### Quick start: one command, any OS

```bash
python run_app.py
```

`run_app.py` handles everything and needs only the Python standard library to start. It creates `.venv/` and installs `requirements.txt` on the first run only, builds the data and scores if they are missing, and opens the dashboard in your browser. Options: `--refresh` regenerates the data, `--test` runs pytest first, and `--port 8502` / `--no-browser` control the server.

### Step by step

```bash
# 1. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate            # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

# 2. Run everything: generate data -> SQL rules -> ML triage -> pytest -> summary
./run.sh

# 3. Launch the dashboard
streamlit run app.py                 # or: ./run.sh --app
```

Run individual stages:

```bash
python -m src.generate_data          # data/transactions.parquet
python -m src.rules                  # data/transactions_ruled.parquet
python -m src.pipeline               # full pipeline -> scored_transactions.parquet + metrics.json
python -m pytest -v                  # test suite
```

---

## Project Structure

```
├── run_app.py                # one-file launcher: setup + pipeline + dashboard (any OS)
├── app.py                    # Streamlit + Plotly executive audit dashboard
├── run.sh                    # one-command runner (add --app to launch the dashboard)
├── requirements.txt
├── pytest.ini
├── data/                     # generated artefacts (gitignored)
├── src/
│   ├── generate_data.py      # deterministic synthetic ledger with labelled anomalies
│   ├── rules.py              # DuckDB SQL control rules (CTEs + window functions)
│   ├── model.py              # features, Isolation Forest, triage score, rationale, metrics
│   └── pipeline.py           # end-to-end orchestration + console summary
└── tests/
    └── test_pipeline.py      # schema, SQL rule edge cases, score bounds, tiers, outputs
```

## Testing

`pytest` runs 32 tests, including:
- **Data:** schema, dtypes, volume, anomaly rate (2–3%), label integrity, and seed determinism.
- **SQL rules on hand-built edge cases:** a burst of 4 in 8 minutes fires, while 3 transactions or 4 spread over 12 minutes do not. Partitioning by account. Amount baseline minimum. The $10,000 and $8,999 structuring boundaries. A configurable 2+ structuring threshold.
- **SQL rules on the full dataset:** recall per injected family, and `rule_count` / `rule_flag` consistency.
- **Scoring:** all scores stay within 0–100, tiers are valid and match the thresholds, tier risk is monotonic, the IF flag rate matches the contamination setting, and every exception has an audit rationale.
- **Outputs:** artefacts are written and non-empty, `metrics.json` has the expected structure, and combined triage beats static rules on precision and F1.

## Limitations and Next Steps

- The data is **synthetic**. The injected patterns are realistic but simplified, so the absolute numbers show how the method works rather than how it would perform on production data.
- Triage weights and tier cut-offs were calibrated against the labelled synthetic sample. In production they would be set on a labelled validation period and governed under model-risk management (SR 11-7 / E-23), with periodic recalibration.
- The Isolation Forest is fit in-sample for a batch, look-back control test. Continuous monitoring would train on a trailing window and score new transactions out of sample.
- Possible extensions: alert-to-case feedback loop (supervised re-ranking), SHAP-style feature attributions, peer-group baselines, and network features for mule-account detection.
