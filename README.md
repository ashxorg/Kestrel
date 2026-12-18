<div align="center">

# Bank Transaction Anomaly & Control-Testing Engine

### Fewer, better alerts: SQL controls and machine learning fused into one auditable risk score.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20window%20functions-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-audit%20console-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-149%20passing-2ea44f)](#quality)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Precision 0.766 → 0.940** · **78.7% fewer false positives** · **98.1% recall on fraud that static rules miss** · **~218 analyst hours back per year**

![Executive Overview](docs/screenshots/executive_overview.png)

</div>

---

## The problem

Bank transaction-monitoring controls run on static thresholds: velocity limits, large-amount triggers and structuring checks under the $10k reporting line. Regulators trust them because they're transparent. They also fail in two predictable ways:

- **They drown analysts in noise.** Every rule hit joins the same review queue, including the commuter who tapped transit four times in eight minutes.
- **They miss what doesn't break a threshold.** An account takeover at 3 a.m., from an offshore jurisdiction, through a channel the customer has never used, for only 2x normal spend, slips past every rule.

## The solution

This engine keeps the deterministic SQL controls as the **auditable backbone** and layers an **unsupervised Isolation Forest** on top. Both signals fuse into a single **0–100 triage score**, so analysts work the riskiest cases first and every decision carries a plain-English audit rationale.

The engine is a complete, tested product:

- **A reproducible pipeline** that runs in about 9 seconds on 50,000 transactions.
- **An institutional audit console** with six tabs.
- **Plain-English investigations** that compile to SQL.
- **A what-if policy simulator.**
- **Scoring for your own files.**

---

## Results

Benchmarked against labelled ground truth on a 50,000-transaction, 1,000-account, 30-day ledger with **1,258 injected anomalies**. The figures come straight from `data/metrics.json` and are identical on every run (`seed=42`).

| Approach | Precision | Recall | F1 | Cases to review | False positives |
|---|---:|---:|---:|---:|---:|
| Static SQL Rules | 0.766 | 0.782 | 0.774 | 1,284 | 300 |
| Isolation Forest only | 0.655 | 0.651 | 0.653 | 1,250 | 431 |
| **Combined Triage** | **0.940** | **0.796** | **0.862** | **1,066** | **64** |

| Business impact | |
|---|---|
| Priority review queue | **1,284 → 1,066 cases** (17.0% smaller) |
| False-positive reviews | **300 → 64** (78.7% fewer) |
| Critical tier | **254 of 254** cases are confirmed anomalies (100% precision) |
| Coverage | **98.6%** of all injected anomalies land at Medium tier or above |
| Analyst capacity | **18.2 h saved per 30-day cycle**, about **218 h a year** (estimated at 5 min per case) |

**Rules and ML cover each other's blind spots.** Recall by anomaly type:

| Anomaly type | n | Static Rules | Isolation Forest | **Combined Triage** |
|---|---:|---:|---:|---:|
| Structuring (3+ txns in [$9,000, $10,000) within 24h) | 235 | 100.0% | 100.0% | **100.0%** |
| Velocity spike (4+ txns in 10 min) | 423 | 100.0% | 75.2% | **76.6%** |
| Amount outlier (3x–8x baseline) | 340 | 94.1% | 1.8% | **55.3%** |
| **Subtle foreign / channel takeover** | 260 | **2.3%** | 100.0% | **98.1%** |

Static rules catch just 2.3% of account takeovers; combined triage catches 98.1%. At the same time it demotes weak rule hits, such as amounts that barely clear 3x and benign transit bursts: **271 of the 300 static-rule false positives** move out of the priority queue into standard review. They are still reviewed, just not first.

---

## The audit console

Six tabs, dark by default with a one-click light mode. Risk tiers are encoded by colour **and** shape (◆ Critical · ▲ High · ● Medium · ■ Low), so they read correctly for colour-blind viewers. Every panel is error-guarded, and viewers never see a stack trace.

### Ask the ledger in plain English

![Investigate](docs/screenshots/investigate.png)

Type a question or click an example. It becomes live filters, highlighted matches, an executive summary and the **exact SQL that ran**:

| Prompt | What comes back |
|---|---|
| `show critical structuring above $9k` | 234 transactions on 60 accounts, $2.23M of exposure, 100% confirmed by ground truth |
| `foreign accounts with triage > 80` | No matches, with the reason: *"Without the 'triage score > 80' filter, 1,409 transactions match and the highest triage score among them is 77."* |
| `top 10 accounts by velocity spikes` | A ranked account chart; one click opens any account in the deep-dive |
| `compare rules vs ML recall` | Live precision, recall and F1 for each approach, scoped to the prompt |
| `ML-only escalations in KY or PA at night` | Offshore, off-hours exceptions that no static rule caught |

**Safe by design.** Each prompt goes through four stages:

1. **Parse:** a deterministic parser turns the prompt into a typed query spec.
2. **Validate:** a strict whitelist rejects anything it doesn't recognise.
3. **Compile:** the spec becomes DuckDB SQL with escaped literals.
4. **Run:** the SQL executes against the scored data.

The prompt text itself is never executed, so `'; DROP TABLE scored; --` simply matches nothing.

**No API key is needed.** To add LLM assistance, set `LLM_API_KEY`, `LLM_API_BASE` and `LLM_MODEL` for any chat-completions-compatible endpoint. The model can only return a query spec, which goes through the same validator, and any failure falls back to the deterministic parser.

### Tune policy before you deploy it

![What-If Simulator](docs/screenshots/what_if_simulator.png)

Move a lever and tiers, queue size, precision/recall and analyst hours recompute instantly:

- **Rule vs ML weight**
- **Isolation Forest contamination** (re-thresholded on stored scores, never refit)
- **Tier cut-offs**
- **Structuring band**
- **Minutes per case**

The trade-off curve shows the precision/recall/workload frontier for every cut-off. Use **Save Scenario** to compare policies side by side and export them. The production scenario reproduces `metrics.json` exactly, and a test enforces it.

### Investigate any account

![Account Deep-Dive](docs/screenshots/account_deep_dive.png)

The deep-dive shows:

- the account's full timeline (marker size = triage score, shape = tier)
- the controls that fired and the audit rationale, ready to paste into a case file
- a behavioural signal profile ranking each feature against the whole population: spend vs typical, 10-minute and 24-hour velocity, foreign activity, near-$10k amounts, channel rarity and off-hours timing

Selections flow across the whole console. Lasso points on the scatter, and they filter the queue and load the deep-dive.

### Score your own data

Drop in a CSV, TSV or Parquet file.

- **Headers are mapped automatically.** `Customer ID`, `Posted At` and `Txn Amount` are all recognised, and any field can be overridden.
- **Messy data is handled.** Timestamps can be mixed formats, time-zone aware or epoch numbers. Invalid rows are dropped with a warning, and duplicate IDs are resolved.
- **Labels are optional.** A 0/1 label column (for example `is_fraud`) unlocks precision and recall.
- **The whole console switches to your data** in seconds, scored entirely in memory.

<details>
<summary><b>Light mode</b></summary>

![Light mode](docs/screenshots/light_mode.png)

</details>

---

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        G["generate_data.py<br/>50k txns · 1k accounts · seed 42<br/>+ labelled anomalies"]
        U["Uploaded CSV / Parquet"]
    end
    S["schema.py<br/>column mapping · type coercion<br/>null / bound checks"]
    R["rules.py · DuckDB SQL<br/>velocity · amount outlier · structuring<br/>RANGE windows on epoch ms"]
    M["model.py · scikit-learn<br/>SQL features → Isolation Forest<br/>rule severity → triage score + tier<br/>audit rationale · benchmark"]
    O[("scored_transactions.parquet<br/>metrics.json")]
    subgraph Console["app.py · Streamlit + Plotly"]
        OV["Executive Overview"]
        IN["Investigate"]
        Q["Exception Queue"]
        D["Account Deep-Dive"]
        W["What-If Simulator"]
        SD["Score Your Data"]
    end
    QE["query_engine.py<br/>prompt → QuerySpec → SQL"]
    L["llm.py (optional)<br/>prompt → JSON spec"]
    SIM["simulate.py<br/>re-threshold · re-tier · re-run controls"]

    G --> S --> R --> M --> O --> OV & Q & D
    U --> SD --> S
    IN --> QE --> O
    L -. validated spec .-> QE
    W --> SIM --> O
```

**1. Validate.** The generated ledger and uploads alike pass one schema gate (`src/schema.py`). It maps columns, coerces types, parses timestamps, drops invalid rows with warnings, de-duplicates IDs and derives `is_foreign` from each account's home country.

**2. Test the controls in SQL.** Each control is a DuckDB `RANGE` window over exact epoch milliseconds, so window boundaries are precise to the millisecond:

```sql
-- Trailing count closes a 10-minute window at each transaction ...
COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_ms
               RANGE BETWEEN 599999 PRECEDING AND CURRENT ROW)         AS txns_trailing_10m
-- ... and a forward-looking MAX flags *every* member of the burst, not just the last one
MAX(txns_trailing_10m) OVER (PARTITION BY account_id ORDER BY ts_ms
               RANGE BETWEEN CURRENT ROW AND 599999 FOLLOWING)         AS velocity_peak_10m
```

| Control | Fires when |
|---|---|
| Velocity spike | 4+ transactions from one account inside any 10-minute window |
| Amount outlier | amount > 3x the account's trailing 30-day average of **prior** transactions (min. 5 prior) |
| Structuring | 3+ transactions in **[$9,000, $10,000)** inside any 24-hour window |

**3. Score the anomalies.** Eleven behavioural features, built with SQL window functions, feed an `IsolationForest(contamination=0.025, n_estimators=300, random_state=42)`, including amount, spend vs account typical, 10-minute and 24-hour velocity, foreign activity, near-$10k amounts, off-hours timing, channel rarity and foreign rarity.

**4. Fuse into one triage score.**
- **Rule severity (0–100)** scales with the size of the breach: structuring starts at 85, velocity at 55 and amount outliers at 50. Each extra control that fires adds +10.
- **If a control fired:** `0.70 × rule severity + 0.30 × ML score`.
- **If no control fired:** `0.90 × ML score`, an ML-only escalation.
- **Tiers:** Critical ≥ 85 · High ≥ 65 · Medium ≥ 40 · Low.

**5. Explain every case.** Each exception gets a rationale an auditor can file as-is:

> *HIGH (triage 69/100). No static control fired; escalated by ML - ML anomaly score 76/100 driven by rare foreign activity (SC), off-hours timing (01:25), 2.9x typical spend. Action: Priority analyst review; contact customer to verify activity.*

---

## Quick start

```bash
python run_app.py
```

That one command:

1. creates a virtual environment
2. installs the dependencies (first run only)
3. builds and scores the data
4. opens the console in your browser

It works on Windows, macOS and Linux, and needs nothing beyond Python to start.

| Option | Effect |
|---|---|
| `--refresh` | Regenerate the data |
| `--test` | Run the test suite first |
| `--port 8502` | Serve on a different port |
| `--no-browser` | Don't open a browser |

<details>
<summary><b>Step by step</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate            # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

./run.sh                             # generate → validate → controls → triage → tests → summary
streamlit run app.py                 # or: ./run.sh --app
```

Individual stages:

```bash
python -m src.generate_data          # data/transactions.parquet
python -m src.rules                  # data/transactions_ruled.parquet
python -m src.pipeline               # scored_transactions.parquet + metrics.json
python -m pytest -v                  # 149 tests
```

</details>

---

## Quality

**149 tests, all offline, under a minute.** The suite pins the behaviour that matters in a control-testing tool:

| Suite | Tests | What it proves |
|---|---:|---|
| `test_pipeline.py` | 53 | **Controls fire exactly at their boundaries:** 4 in 8 min fires, while 3 in 10 min or 4 in 12 min don't; $9,999.995 and $10,000 structuring edges. Duplicate-ID safety, NaN/Inf-safe scoring, atomic writes, byte-identical re-runs. |
| `test_query_engine.py` | 36 | Prompt parsing, strict spec validation, injection-safe SQL, empty-result explanations. |
| `test_ui.py` | 20 | Filter semantics, every chart in both themes, selection sync, HTML escaping. |
| `test_schema.py` | 16 | File formats, header mapping, messy timestamps, label coercion, reviewed mappings. |
| `test_simulate.py` | 15 | The production scenario reproduces `metrics.json` exactly; every lever moves results in the right direction. |
| `test_llm.py` | 9 | The LLM hook is off unless configured; malformed or hostile replies fall back safely (mocked, no network). |

Engineering choices that keep it trustworthy:
- **Deterministic everywhere.** Seeded data and model, stable sort orders and atomic output writes give identical results on every run.
- **Exact windows.** Integer-millisecond `RANGE` frames, a half-open structuring band, and joins on an internal row ID so duplicate transaction IDs can't fan out rows.
- **No re-fitting for what-ifs.** The raw Isolation Forest score is stored, so changing contamination is a percentile re-threshold that is mathematically identical to refitting.
- **Never leak a traceback.** Sections are guarded, error details are hidden from viewers, and every user-supplied string is HTML-escaped.

---

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| SQL engine | DuckDB: CTEs, `RANGE` window frames, `COUNT/AVG/SUM/MAX/MEDIAN OVER` |
| Data | pandas, NumPy, PyArrow (Parquet) |
| Machine learning | scikit-learn: `IsolationForest`, precision / recall / F1 |
| Interface | Streamlit (native light/dark themes, selection events), Plotly |
| Optional NLQ | Any chat-completions-compatible endpoint, called with the standard library only |
| Quality | pytest (149 tests), Bash runner, cross-platform launcher |

<details>
<summary><b>Project structure</b></summary>

```
├── run_app.py                # one-command launcher: setup + pipeline + console (any OS)
├── app.py                    # Streamlit audit console (six tabs)
├── run.sh                    # pipeline + tests + benchmark summary (--app to launch)
├── src/
│   ├── generate_data.py      # deterministic synthetic ledger with labelled anomalies
│   ├── schema.py             # input validation, column mapping, file reading
│   ├── rules.py              # DuckDB SQL control rules (CTEs + window functions)
│   ├── model.py              # features, Isolation Forest, triage score, rationale, metrics
│   ├── pipeline.py           # orchestration, atomic outputs, in-memory upload scoring
│   ├── query_engine.py       # prompt → validated QuerySpec → DuckDB SQL + summary
│   ├── llm.py                # optional, vendor-neutral LLM hook with safe fallback
│   └── simulate.py           # what-if triage simulator and cut-off trade-off curve
├── ui/
│   ├── theme.py              # validated palettes, CSS design system, Plotly layout
│   ├── charts.py             # pure Plotly figure builders
│   ├── components.py         # escaped HTML components (KPI bento, badges, callouts)
│   ├── filters.py            # sidebar filter model
│   └── state.py              # session persistence + theme bridge
├── tests/                    # 149 tests across six suites
├── docs/screenshots/
└── data/                     # generated artefacts (gitignored)
```

</details>

---

## Roadmap

The demo ledger is synthetic by design: labelled ground truth is what makes every number above measurable. Taking the engine to production data is a natural next step:

- **Calibrate on a labelled validation period** and govern the weights and cut-offs under model-risk management (SR 11-7 / E-23). The what-if simulator is built for exactly that review.
- **Score out of sample:** train on a trailing window and score new transactions as they arrive, for continuous monitoring.
- **Close the loop:** feed analyst case outcomes back as a supervised re-ranker.
- **Add richer signals:** peer-group baselines, network features for mule-account detection, and SHAP attributions on a surrogate model.

---

## License

Released under the [MIT License](LICENSE).
