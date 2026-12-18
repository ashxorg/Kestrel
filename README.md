# Bank Transaction Anomaly & Control-Testing Engine

**Automated compliance control testing that combines DuckDB SQL control rules with an unsupervised Isolation Forest into one 0–100 risk-triage score. The results are served in an institutional audit console with plain-English investigations, a what-if policy simulator and scoring for your own files.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20window%20functions-FFF000?logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-audit%20console-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-149%20passing-2ea44f)

Everything runs 100% locally. No API keys or cloud services are needed, and results are fully reproducible (`seed=42`). An LLM can optionally assist the prompt bar, but it is never required.

---

## Problem Statement

Banks test their transaction-monitoring controls with static, threshold-based rules: velocity limits, large-amount triggers and structuring detection under the $10k CTR/LCTR reporting line. These rules are auditable and regulator-friendly, but they cause two problems:

1. **Alert fatigue.** Every rule hit lands in the same manual review queue. A large share are false positives (a commuter tapping transit four times in eight minutes, or a customer making one large purchase), and analysts spend hours closing them.
2. **Blind spots.** Behaviour that breaks no single threshold slips through. One example is an account-takeover payment made at 3 a.m. from an offshore jurisdiction, through a channel the customer has never used, for only 2x their normal spend.

This project builds the **automated control-testing workflow** that a Controls Testing / AI & Automation team would run. Static SQL controls are kept as the auditable baseline. An unsupervised anomaly detector is layered on top, and both signals are fused into a single **risk-triage score**, so analysts work the riskiest exceptions first. Each step is benchmarked against labelled ground truth.

---

## Key Results

These are **verified** results from `./run.sh` on a 50,000-transaction, 1,000-account, 30-day synthetic ledger with **1,258 injected anomalies (2.52%)**. The numbers are copied from `data/metrics.json` and are reproduced byte-for-byte on every run.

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
| Injected anomalies captured at Medium tier or above | **98.6%** |
| Risk tiers | Critical 254 · High 812 · Medium 2,520 · Low 46,414 |

**Recall by injected anomaly type.** Rules and ML each cover different gaps:

| Anomaly type | n | Static Rules | Isolation Forest | Combined Triage |
|---|---:|---:|---:|---:|
| Structuring (3+ txns in [$9,000, $10,000) / 24h) | 235 | 100.0% | 100.0% | 100.0% |
| Velocity spike (4+ txns / 10 min) | 423 | 100.0% | 75.2% | 76.6% |
| Amount outlier (3x–8x baseline) | 340 | 94.1% | 1.8% | 55.3% |
| **Subtle foreign / channel takeover** | 260 | **2.3%** | **100.0%** | **98.1%** |

> **Reading the results.** Static rules miss almost all of the subtle account-takeover pattern (2.3% recall), while the Isolation Forest catches all of it. Combined triage keeps the deterministic controls as the backbone. It promotes ML-only exceptions and demotes weak rule hits, for example amounts that barely clear 3x or benign transit-tap bursts. As a result, 271 of the 300 static-rule false positives are routed to the Medium (standard) queue instead of the priority queue. The amount-outlier and velocity cases that are not in Critical/High mostly sit in Medium, where they are still reviewed, just not first.

**Verification run** (Windows 11, Python 3.14, DuckDB 2.0, scikit-learn 1.10, Streamlit 1.68):

| Check | Result |
|---|---|
| `./run.sh` | generate → controls → triage → tests → summary; pipeline **9.2 s** |
| `python -m pytest -v` | **149 passed** |
| `python -m py_compile app.py src/*.py tests/*.py` | clean |
| Re-run idempotency | identical `metrics.json` (apart from the timestamp) and an identical scored Parquet hash |

---

## The Audit Console

`streamlit run app.py` opens a six-tab console. It defaults to an institutional dark-slate theme, and a sidebar toggle switches to light; the choice persists across reloads. Risk tiers are encoded by colour (Critical crimson, High amber, Medium indigo, Low teal) **and** by marker shape and glyph (◆ ▲ ● ■), so the colours never carry meaning alone. Every panel is wrapped in an error guard, and viewers see a friendly message instead of a traceback.

| Tab | What it does |
|---|---|
| **Executive Overview** | Sticky header and KPI bento: total transactions, flagged exceptions, Critical/High queue, precision · recall · F1, queue reduction vs rules, and analyst hours saved, each with delta badges. A multi-tier **Amount vs ML score** scatter shows an audit-card hover; a lasso, box or click selection syncs to the queue and the deep-dive. Also here: **control rule breakdown** (confirmed vs false positive), the **control overlap matrix**, the **anomaly pulse** (daily/hourly volume plus rolling 24h structuring alerts) and the **model benchmark** (grouped P/R/F1 plus review-queue size). |
| **Investigate** | A plain-English prompt bar with one-click examples. Every prompt becomes live filters, highlighted matches, an executive summary and the **exact SQL that ran** (see below). |
| **Exception Queue** | A sortable triage queue with a full-text search over the audit rationale, a "scatter selection only" toggle and an optional ground-truth column. Selecting a row loads it into the deep-dive. CSV export. |
| **Account Deep-Dive** | Account KPIs, a transaction timeline (size = triage, shape = tier), the transaction under review with its controls and audit rationale, and a **behavioural signal profile**: population percentiles for spend vs typical (`ratio_to_account_avg`), `txns_last_10m`, `txns_last_24h`, `is_foreign`, `is_near_10k`, channel rarity and off-hours timing. |
| **What-If Simulator** | Policy levers recompute tiers, queue, precision/recall and hours saved live. A cut-off trade-off curve and a **Save Scenario** comparison table support side-by-side review. |
| **Score Your Data** | Upload a CSV/TSV/Parquet file. Headers are auto-mapped, any field can be overridden, and the file is scored in memory. The whole console then switches to your data. |

### Prompt-driven investigations

Type a question, or click an example chip:

| Prompt | Result on the demo ledger |
|---|---|
| `show critical structuring above $9k` | 234 transactions on 60 accounts, $2.23M of exposure. 100% sit in the priority queue and ground truth confirms all 234. |
| `foreign accounts with triage > 80` | No matches. The summary explains why: *"Without the 'triage score > 80' filter, 1,409 transactions match and the highest triage score among them is 77."* |
| `top 10 accounts by velocity spikes` | A ranked account bar chart and table; one click opens any account in the deep-dive. |
| `compare rules vs ML recall` | Precision/recall/F1 and queue size per approach, recomputed live for the prompt's scope. |
| `ML-only escalations in KY or PA at night` | Exceptions that no static control caught, filtered to offshore jurisdictions and 00:00–05:59. |
| `false positives from the amount outlier rule` | Rule hits that ground truth rejects, which are candidates for threshold tuning. |

How a prompt is processed:

1. **Parse.** A deterministic regex parser (`src/query_engine.py`) maps the prompt to a typed `QuerySpec`: tiers, controls, amount/triage/ML conditions, foreign flag, countries, channels, accounts, dates, off-hours, ground-truth label, top-N ranking or comparison. It needs no keys.
2. **Validate.** `QuerySpec.from_dict` is a strict whitelist. Unknown fields, operators or identifiers are rejected.
3. **Compile.** `to_sql` emits a DuckDB statement with escaped literals, which runs against the scored table. The prompt text itself is never executed as SQL; a prompt like `'; DROP TABLE scored; --` simply matches nothing.
4. **Explain.** The UI shows the filter chips, an executive summary (match count, exposure, priority share, ground-truth hit rate and the riskiest case) and the SQL. Matches are highlighted on the scatter and can be sent to the Exception Queue with one click.

**Optional LLM assist.** If you set **all three** of `LLM_API_KEY`, `LLM_API_BASE` (any HTTPS chat-completions-compatible endpoint; `/chat/completions` is appended) and `LLM_MODEL`, prompts are first translated by the model. The model only ever returns a JSON spec, which still passes through the same whitelist validator and SQL compiler. A missing key, network error, timeout or off-schema reply silently falls back to the deterministic parser.

### What-if triage simulator

| Lever | Effect |
|---|---|
| Rule weight vs ML | Re-blends rule severity and ML score when a control fires |
| Isolation Forest contamination | Re-thresholds the stored raw IF scores (`ml_flag_from_raw`) without refitting; this changes the IF benchmark and the exception set |
| High / Critical cut-offs | Re-tiers every transaction and resizes the priority queue |
| Structuring band ($min–$max) | Re-runs the DuckDB controls with the new half-open band (results are cached per band) |
| Analyst minutes per case | Rescales the hours-saved and annualised capacity figures |

The default scenario reproduces `metrics.json` **exactly**, and this is enforced by a test. Each scenario is deterministic, so saved scenarios can be compared and exported to CSV with confidence.

### Score your own data

- **Required fields:** account, timestamp and amount, under any header names. Synonyms such as `Customer ID`, `Posted At` and `Txn Amount` are auto-mapped, and every field can be overridden from a dropdown.
- **Optional fields:** transaction id, merchant category, country, channel and foreign flag. A 0/1 label (for example `is_fraud`) unlocks precision and recall.
- **Validation:** invalid or null rows are dropped with a warning. Timestamps can be mixed formats, time-zone aware or epoch numbers. Duplicate ids are de-duplicated. Up to 1,000,000 rows are accepted.

### Screenshots

To capture fresh screenshots for this README:

1. `python run_app.py`, or `./run.sh` and then `streamlit run app.py`.
2. Use a browser window about 1600 px wide. Capture the **Executive Overview**, **Investigate** (click the *show critical structuring above $9k* chip), **What-If Simulator** and **Account Deep-Dive** tabs in dark mode, then toggle **Dark mode** off for a light capture.
3. Save the images as PNGs under `docs/screenshots/` (for example `executive_overview.png`, `investigate.png`, `what_if.png`, `deep_dive.png`) and reference them here with `![Executive Overview](docs/screenshots/executive_overview.png)`.

---

## Architecture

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

`src/pipeline.py` orchestrates generate → validate → controls → triage and writes its outputs atomically. `run.sh` adds the test suite and a benchmark summary, and `run_app.py` wraps environment setup, the pipeline and the launch into one cross-platform command.

### 1. Synthetic data with ground truth (`src/generate_data.py`)
The ledger covers retail (92%) and small-business (8%) accounts. Each account has its own spend baseline, channel mix, home country (CA/US), daily rhythm, and travel behaviour (15% of customers are travellers). Four labelled anomaly families are injected. Benign noise is included on purpose so the rules are not trivially perfect: transit-tap bursts, business invoices near $10k, one-off foreign online purchases, and genuine travel.

### 2. Schema validation (`src/schema.py`)
Every input passes the same gate, whether it is the generated ledger or an upload. The gate maps columns (explicit mapping, then exact names, then synonyms), coerces types, parses mixed-format or epoch timestamps, drops null and invalid rows with warnings, takes absolute values of negative amounts, de-duplicates transaction ids, derives `is_foreign` from each account's home country, and checks that labels are binary.

### 3. SQL control rules (`src/rules.py`)
Timestamps become exact integer epoch **milliseconds** (`epoch_ms`), so each control is a `RANGE` window per account with no rounding at the boundaries:

```sql
-- Trailing count closes a 10-minute window at each transaction ...
COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_ms
               RANGE BETWEEN 599999 PRECEDING AND CURRENT ROW)         AS txns_trailing_10m
-- ... and a forward-looking MAX flags *every* member of the burst, not just the last one
MAX(txns_trailing_10m) OVER (PARTITION BY account_id ORDER BY ts_ms
               RANGE BETWEEN CURRENT ROW AND 599999 FOLLOWING)         AS velocity_peak_10m
```

| Control | Logic |
|---|---|
| `rule_velocity_spike` | 4+ transactions from one account inside any 10-minute window |
| `rule_amount_outlier` | amount > 3x the account's trailing 30-day average of **prior** transactions, with at least 5 prior transactions as a baseline |
| `rule_structuring` | 3+ transactions in the half-open band **[$9,000, $10,000)** inside any 24-hour window (configurable) |

The CTEs join on an internal row id, never on `txn_id`, so duplicate ids cannot fan rows out. Outputs: `rule_flag` (0/1), `rule_count` (0–3), `rules_triggered`, plus diagnostic window columns.

### 4. ML anomaly detection and triage (`src/model.py`)
- **Features**, computed with DuckDB window functions: `amount`, `log_amount`, `ratio_to_account_avg`, `txns_last_24h`, `txns_last_10m`, `is_foreign`, `is_near_10k`, plus four behavioural context features: `txns_window_10m`, `is_off_hours`, `channel_rarity` and `foreign_rarity`. Infinite and NaN ratios are neutralised before fitting.
- **Isolation Forest:** `IsolationForest(contamination=0.025, n_estimators=300, random_state=42)`.
  - Raw scores are normalised to a 0–100 `ml_anomaly_score`, and the raw score is kept for the what-if simulator.
  - The flag comes from the fitted `offset_`, which is identical to `predict` and avoids a second scoring pass.
- **Rule severity (0–100)** scales with the size of the breach. Structuring starts at 85, velocity at 55 (+10 per extra transaction), and amount outliers at 50 (+15 per 1x above the 3x multiple). Each additional control that fires adds 10.
- **Triage score:**
  - if a control fired: `0.70 × rule severity + 0.30 × ML score`
  - if no control fired: `0.90 × ML score` (an ML-only escalation, discounted because no deterministic control triggered)
- **Risk tiers:** Critical ≥ 85, High ≥ 65, Medium ≥ 40, Low < 40. The **priority queue** is Critical + High.
- **Audit rationale:** each exception gets a plain-English `audit_reason` that an auditor can paste into a case file, for example:
  > *HIGH (triage 69/100). No static control fired; escalated by ML - ML anomaly score 76/100 driven by rare foreign activity (SC), off-hours timing (01:25), 2.9x typical spend. Action: Priority analyst review; contact customer to verify activity.*
- **Unlabelled data:** precision and recall are reported as `n/a`, while the queue and capacity metrics are still computed.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| SQL engine | DuckDB (CTEs, `RANGE` window frames on epoch ms, `COUNT/AVG/SUM/MAX/MEDIAN OVER`) |
| Data | pandas, NumPy, PyArrow (Parquet) |
| Machine learning | scikit-learn (`IsolationForest`, precision / recall / F1) |
| Visualisation | Streamlit 1.68 (native light/dark themes, selection events), Plotly |
| Optional NLQ | Any chat-completions-compatible LLM endpoint via the standard library (`urllib`) |
| Testing | pytest (149 tests) |
| Automation | Bash runner (`run.sh`), cross-platform launcher (`run_app.py`) |

---

## How to Run

### Quick start: one command, any OS

```bash
python run_app.py
```

`run_app.py` handles everything and needs only the Python standard library to start. It creates `.venv/` and installs `requirements.txt` on the first run only, builds the data and scores if they are missing, and opens the console in your browser.

| Option | Effect |
|---|---|
| `--refresh` | Regenerate the data |
| `--test` | Run pytest first |
| `--port 8502` | Serve on a different port |
| `--no-browser` | Don't open a browser |

### Step by step

```bash
# 1. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate            # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

# 2. Run everything: generate data -> validate -> SQL rules -> ML triage -> pytest -> summary
./run.sh

# 3. Launch the console
streamlit run app.py                 # or: ./run.sh --app
```

Run individual stages:

```bash
python -m src.generate_data          # data/transactions.parquet
python -m src.rules                  # data/transactions_ruled.parquet
python -m src.pipeline               # full pipeline -> scored_transactions.parquet + metrics.json
python -m pytest -v                  # test suite
```

Optional LLM assist for the prompt bar (all three variables are required; otherwise the deterministic parser is used):

```bash
export LLM_API_KEY=...  LLM_API_BASE=https://your-endpoint/v1  LLM_MODEL=your-model
```

---

## Project Structure

```
├── run_app.py                # one-file launcher: setup + pipeline + console (any OS)
├── app.py                    # Streamlit audit console (six tabs)
├── run.sh                    # one-command runner (add --app to launch the console)
├── requirements.txt
├── pytest.ini
├── .streamlit/config.toml    # light/dark themes, no traceback details, upload limit
├── data/                     # generated artefacts (gitignored)
├── src/
│   ├── generate_data.py      # deterministic synthetic ledger with labelled anomalies
│   ├── schema.py             # input validation, column mapping, file reading
│   ├── rules.py              # DuckDB SQL control rules (CTEs + window functions)
│   ├── model.py              # features, Isolation Forest, triage score, rationale, metrics
│   ├── pipeline.py           # orchestration, atomic outputs, in-memory upload scoring
│   ├── query_engine.py       # prompt -> validated QuerySpec -> DuckDB SQL + summary
│   ├── llm.py                # optional, vendor-neutral LLM hook with safe fallback
│   └── simulate.py           # what-if triage simulator and cut-off trade-off curve
├── ui/
│   ├── theme.py              # validated palettes, CSS design system, Plotly layout
│   ├── charts.py             # pure Plotly figure builders
│   ├── components.py         # escaped HTML components (KPI bento, badges, callouts)
│   ├── filters.py            # sidebar filter model
│   └── state.py              # session persistence + theme bridge
└── tests/
    ├── test_pipeline.py      # data, SQL rule edge cases, scoring, determinism, hardening
    ├── test_schema.py        # file reading, column mapping, validation, upload scoring
    ├── test_query_engine.py  # prompt parsing, SQL translation, execution, summaries
    ├── test_simulate.py      # baseline fidelity, levers, validation, trade-off curve
    ├── test_llm.py           # LLM hook with a mocked endpoint (no network)
    └── test_ui.py            # filters, chart builders, HTML escaping
```

## Testing

`pytest` runs **149 tests**. All run offline and finish in under a minute.

| File | Tests | Coverage |
|---|---:|---|
| `test_pipeline.py` | 53 | **Data:** schema, dtypes, anomaly rate, label integrity, seed determinism. **SQL rules on edge cases:** a burst of 4 in 8 min fires, while 3 in 10 min or 4 in 12 min do not; exact window boundaries; the $9,999.995 and $10,000 structuring edges; duplicate-id safety; string timestamps. **Scoring:** 0–100 bounds, tier thresholds, IF rate vs contamination, audit rationale on every exception, NaN/Inf safety. **Outputs:** atomic writes, idempotent re-runs, unlabelled data. |
| `test_schema.py` | 16 | CSV/TSV/Parquet reading, header synonyms, explicit mappings, null and negative handling, mixed time zones, epoch timestamps, label coercion, and reviewed mappings that keep an unmapped label unmapped. |
| `test_query_engine.py` | 36 | Prompt parsing (tiers, amounts like `$9k`, ids, dates, top-N), strict spec validation, injection-safe SQL, empty-result relaxation hints, comparison and ranking queries. |
| `test_simulate.py` | 15 | The default scenario reproduces `metrics.json` exactly; lever monotonicity; contamination re-thresholding; structuring-band re-runs; invalid scenarios rejected. |
| `test_llm.py` | 9 | Disabled unless fully configured; valid specs used; malformed, off-schema or `http://` replies and network errors fall back to the parser. |
| `test_ui.py` | 20 | Filter semantics, every chart builder in both themes, selection ids on the scatter, distinct tier symbols, HTML escaping of all components. |

## Limitations and Next Steps

- The data is **synthetic**. The injected patterns are realistic but simplified, so the absolute numbers show how the method works rather than how it would perform on production data.
- Triage weights and tier cut-offs were calibrated against the labelled synthetic sample. In production they would be set on a labelled validation period and governed under model-risk management (SR 11-7 / E-23), with periodic recalibration. The what-if simulator is the tool for that review.
- The Isolation Forest is fit in-sample for a batch, look-back control test. Continuous monitoring would train on a trailing window and score new transactions out of sample. Uploaded files are scored by a model fit on that file.
- The behavioural signal profile shows population percentiles, not model attributions: Isolation Forest scores are not additive.
- Possible extensions: an alert-to-case feedback loop (supervised re-ranking), SHAP-style attributions on a surrogate model, peer-group baselines, and network features for mule-account detection.
