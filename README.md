<div align="center">

# Transaction Control-Testing Engine

### Fraud and AML control testing at ledger scale: SQL controls, calibrated machine learning and a local AI copilot in one auditable console.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-out--of--core%20SQL-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGBM%20%2B%20Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-9--page%20console-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-scoring%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-local%20LLM%2C%20%240-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Tests](https://img.shields.io/badge/tests-248%20passing-2ea44f)](#quality)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**6.36M transactions in 7.7 min on a 6 GB laptop** · **review queue 97,323 → 4,181 (−95.7%)** · **99.6% recall out of time** · **leakage measured, not hidden** · **$0 to run**

![Executive overview](docs/screenshots/overview.png)

</div>

---

## What it is

Banks test their transaction-monitoring controls by asking two questions: *does each control catch what it should*, and *how much analyst time does it waste?* This engine answers both, end to end.

- **Ingests** a 6.36-million-row mobile-money ledger (the public PaySim dataset), a synthetic retail-banking ledger, or **any file you upload**.
- **Validates** it against a data contract, then builds bronze, silver and gold Parquet layers out of core with DuckDB.
- **Tests** each SQL control, trains gradient-boosting and Isolation Forest models on a strict time split, and fuses everything into one 0–100 triage score with a plain-English audit rationale per case.
- **Serves** the results through a nine-page Streamlit console, a FastAPI scoring service and a copilot that runs **entirely on your machine** through Ollama. There are no API keys and no cloud calls.

### Built for every seat on a fintech data team

| Role | Where to look |
|---|---|
| **Data analyst** | *Investigate* turns plain English into the exact DuckDB SQL it ran over all 6.36M rows. *Case Queue* exports worklists, and the *What-If* lab re-prices policy changes before they ship. |
| **Data scientist** | *Model Lab* gives an out-of-time evaluation with bootstrap CIs, PR/ROC and calibration curves, review-capacity curves, permutation importance and a **label-leakage ablation**. The [model card](docs/MODEL_CARD.md) is generated on every run. |
| **Data engineer** | The medallion pipeline uses a data contract that blocks bad loads, incremental fingerprint caching, chunked out-of-core scoring and a run manifest with lineage. See *Pipeline & Quality*. |
| **AI/ML engineer** | Training and serving share one SQL feature definition, so there is no skew. The model bundle is versioned and served through FastAPI. The local LLM copilot uses parser-first routing, schema-validated output and grounding that strips invented numbers. |
| **Software engineer** | 248 tests, CI across Python 3.10–3.13, ruff, pre-commit, Docker Compose, typed Pydantic contracts, metadata-driven control packs, and a UI that never shows a stack trace. |

---

## Results on PaySim (out-of-time test)

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) simulates 30 days of mobile-money activity: 6,362,620 transactions, of which 8,213 are fraud. The models train on days 1–12.5, thresholds are tuned on days 12.5–15, and **every number below comes from the unseen test window, days 16–31** (1,176,563 transactions, 4,196 fraud). Fraud prevalence in that window is 4.3× the training rate, so the test also covers drift.

| Approach | Precision | Recall | F1 | Cases to review | Fraud value caught |
|---|---:|---:|---:|---:|---:|
| Incumbent flag (PaySim's built-in rule) | 1.000 | 0.003 | 0.006 | 13 | 1.1% |
| Static SQL controls | 0.043 | 0.997 | 0.082 | 97,323 | 100% |
| Isolation Forest (unsupervised) | 0.191 | 0.481 | 0.273 | 10,563 | 83.9% |
| Behaviour-only gradient boosting | 0.702 | 0.384 | 0.496 | 2,298 | 78.4% |
| Gradient boosting (all features) | 1.000 | 0.991 | 0.996 | 4,159 | 97.2% |
| **Combined triage** | **1.000** | **0.996** | **0.998** | **4,181** | **99.99%** |

Every metric carries a 95% bootstrap interval (2,000 resamples) in the Model Lab.

| Business impact (test window) | |
|---|---|
| Review queue | **97,323 rule alerts → 4,181 priority cases** (95.7% fewer) |
| Analyst time | **7,762 hours saved over 16 days**, about **177,500 hours a year** at 5 minutes per case |
| Fraud value in the priority queue | **$6.57B**, 99.99% of all fraud dollars in the window |
| Risk tiers (full ledger) | Critical 8,160 · High 4 · Medium 150,395 · Low 6,204,061 |

### The honest part: label leakage, measured

A near-perfect score on PaySim is a warning sign, not a trophy. PaySim injects fraud by draining the payer's whole balance, so the balance columns almost encode the label. The engine measures this instead of hiding it:

| Leakage audit | PR-AUC |
|---|---:|
| Gradient boosting with balance fields | 0.9999 |
| **Gradient boosting on behaviour only** (amount, type, hour, recipient fan-in and history) | **0.5113** (ROC-AUC 0.976) |
| The "account drain" SQL control alone | precision 1.00 · recall 0.97 |

**Read the behaviour-only row as the realistic expectation for a production ledger.** At its validation-chosen threshold it flags 2,298 cases at 70% precision, still 16× more precise than the static controls. The overview, the model card and the AI copilot all state this caveat.

### Which controls earn their keep

| SQL control (test window) | Alerts | Precision | Recall |
|---|---:|---:|---:|
| Account drain: the payer's whole balance leaves in one transfer or cash-out | 4,073 | 100% | 97.1% |
| Recipient not credited: the beneficiary's ledger never moves | 2,157 | 97.3% | 50.0% |
| Large transfer: above the $200k reporting line | 78,062 | 1.8% | 34.1% |
| Mule fan-in: 3+ inflows to one recipient within 24h | 20,273 | 0.06% | 0.3% |

The large-transfer rule produces **80% of all alerts at 1.8% precision**. The What-If lab shows what raising its threshold does to workload and recall before anyone changes production.

<details>
<summary><b>Second dataset: synthetic retail-banking ledger (50,000 transactions, labelled)</b></summary>

A deterministic 30-day card and transfer ledger (`seed=42`) with 1,258 injected anomalies: velocity bursts, amount outliers, structuring under $10k and subtle account takeovers. It runs in about 9 seconds and powers the test suite.

| Approach | Precision | Recall | F1 | Cases |
|---|---:|---:|---:|---:|
| Static SQL rules | 0.766 | 0.782 | 0.774 | 1,284 |
| Isolation Forest | 0.655 | 0.651 | 0.653 | 1,250 |
| **Combined triage** | **0.940** | **0.796** | **0.862** | **1,066** |

Static rules catch 2.3% of account takeovers; combined triage catches 98.1%. It also moves 271 of the 300 rule false positives out of the priority queue.

</details>

---

## The console

Nine pages behind a top navigation bar. The theme is dark by default with a light mode, and every page works on every dataset. Risk tiers are encoded by colour **and** shape (◆ Critical · ▲ High · ● Medium · ■ Low), so they stay readable for colour-blind reviewers.

| Page | What it does |
|---|---|
| **Overview** | KPI bento, auto-written insights, a lasso-selectable risk map, control breakdown and overlap, an anomaly pulse over the full ledger, and the approach benchmark |
| **Investigate** | Ask in plain English and get filters, an executive summary, charts and the exact SQL that ran |
| **Case Queue** | Every exception ranked by triage, with its audit rationale and a streamed case narrative; CSV export |
| **Entity 360** | A payer's or recipient's full history (queried from the 6.36M-row ledger), a behavioural signal profile and the case under review |
| **Model Lab** | Out-of-time design, CIs, PR/ROC, calibration, capacity, importance, leakage ablation and control effectiveness |
| **What-If** | Move thresholds and weights; queue size, precision, recall and analyst hours recompute; save and compare scenarios |
| **Pipeline & Quality** | Live lineage graph, stage timings, data-contract results, run manifest and data dictionary |
| **AI Copilot** | Executive briefing, grounded Q&A and case narratives from a local model |
| **Your Data** | Upload or ingest your own ledger; it joins the dataset switcher on every page |

<table>
<tr>
<td width="50%"><img src="docs/screenshots/model_lab.png" alt="Model Lab"/><br/><b>Model Lab:</b> the out-of-time split, bootstrap CIs and leakage audit up front.</td>
<td width="50%"><img src="docs/screenshots/pipeline.png" alt="Pipeline and quality"/><br/><b>Pipeline & Quality:</b> medallion lineage with live row counts, timings and the data contract.</td>
</tr>
<tr>
<td><img src="docs/screenshots/investigate.png" alt="Investigate"/><br/><b>Investigate:</b> "critical transfers above $1m" compiled to SQL over 6.36M rows.</td>
<td><img src="docs/screenshots/copilot.png" alt="AI copilot"/><br/><b>AI Copilot:</b> a board briefing written by a local 3B model from verified findings.</td>
</tr>
<tr>
<td><img src="docs/screenshots/entity.png" alt="Entity 360"/><br/><b>Entity 360:</b> recipient history, signal percentiles and the drafted case.</td>
<td><img src="docs/screenshots/what_if.png" alt="What-if lab"/><br/><b>What-If:</b> re-price policy changes before they reach production.</td>
</tr>
<tr>
<td><img src="docs/screenshots/your_data.png" alt="Your data"/><br/><b>Your Data:</b> PaySim-shaped or any other ledger, auto-mapped.</td>
<td><img src="docs/screenshots/light_mode.png" alt="Light mode"/><br/><b>Light mode</b>, with charts re-themed rather than inverted.</td>
</tr>
</table>

### Ask the ledger in plain English

| Prompt (PaySim) | What comes back |
|---|---|
| `critical transfers above $1m` | 1,355 transactions, with the SQL that found them |
| `top 10 recipients by mule fan-in` | A ranked recipient chart; one click opens Entity 360 |
| `cash-outs where the recipient was not credited` | 1,602 ledger breaks |
| `compare rules vs ML recall` | Precision, recall and F1 per approach, recomputed live for the prompt's scope |
| `account drains missed by triage` | Zero rows, which is itself the answer |

Prompts never execute as SQL. A deterministic parser turns them into a typed `QuerySpec`, a whitelist validates it, and only then is it compiled to SQL with escaped literals. The local model is consulted **only when the parser recognises nothing**. Its JSON goes through the same validator, and grounding drops any date, ID or threshold that isn't in the prompt.

### Local AI copilot: free and private

The copilot runs on [Ollama](https://ollama.com/) (default `qwen2.5:3b`, about 2 GB, CPU-only is fine). Nothing leaves the machine, and the client refuses non-local hosts unless you opt in.

- **Grounded by construction.** For briefings, the engine writes the findings itself: verified sentences, each tied to its approach and its caveat. The model only rephrases them. Small models stop confusing rows of a JSON table when they never have to read one.
- **Streaming**, a warm-up on page load, a fixed context and a seed, so answers are fast and repeatable.
- **Graceful when offline.** Every feature falls back to a deterministic template, so the console and API work without a model.

---

## How it works

```mermaid
flowchart LR
    subgraph Sources
        P["PaySim CSV<br/>6.36M rows"]
        U["Your upload<br/>CSV / TSV / Parquet"]
        G["Synthetic retail<br/>ledger (seed 42)"]
    end
    subgraph Medallion["Medallion pipeline · DuckDB, out of core"]
        B["Bronze<br/>typed Parquet + row ids"]
        DC{{"Data contract<br/>21 checks"}}
        S["Silver<br/>features + SQL controls"]
        M["Models<br/>HistGBM × 2 + IForest<br/>time split · prior correction"]
        GO["Gold<br/>scores · tiers · rationale"]
        E["Evaluation<br/>CIs · curves · ablation"]
    end
    subgraph Serve
        C["Streamlit console<br/>9 pages"]
        A["FastAPI<br/>/score /query /explain"]
        L["Ollama copilot<br/>local only"]
    end
    P & U --> B --> DC --> S --> M --> GO --> E
    G --> S
    GO & E --> C & A
    L -. grounded facts only .-> C & A
```

**Data engineering**
- **Out of core.** DuckDB runs with a 1.5 GB memory cap and spills to disk. Scoring streams 400k-row batches through a Parquet writer. The full ledger never sits in pandas.
- **Data contract.** 21 checks on raw data cover lineage IDs, completeness, domains, non-negative amounts, step range and ledger reconciliation. Errors block the run; warnings are reported. The one current warning is real: PaySim's payer ledger fails to reconcile on 39% of rows, a known simulator artefact.
- **Incremental.** A SHA-256 source fingerprint plus a config hash skip unchanged stages. `--force` rebuilds and `--evaluate-only` re-scores the evaluation alone.
- **Reproducible.** `manifest.json` records the source hash, config hash, library versions, per-stage rows and seconds, and every artefact.

**Modelling**
- **Out-of-time split** by simulation hour: train ≤ step 300, validate ≤ 360, test after that. Nothing from the test window touches training or threshold choice.
- **10% negative sampling with an exact prior correction**, so scores read as calibrated probabilities (test Brier score 0.00001).
- **Two gradient-boosting models.** One uses all 21 features; the other uses only the 12 behavioural ones, as the leakage-safe benchmark. An **Isolation Forest** adds an unsupervised view.
- **Triage fusion.** When a control fires, the score is `0.6 × rule severity + 0.4 × model`; otherwise it is `0.9 × model`. Tiers are Critical ≥ 85, High ≥ 65 and Medium ≥ 40.
- **Recipient features use only past and same-hour activity.** No future information leaks into a score.

Every case gets a rationale an auditor can file as-is:

> *CRITICAL (triage 100/100). Account drain: the payer's entire $181,000.00 balance left in one TRANSFER; Ledger break: recipient C553264065 was not credited the $181,000.00; Fraud model score 100/100. Action: Freeze outbound funds and escalate to the fraud team within 1h; assess for SAR filing.*

**Serving.** The API scores raw transactions through the **same SQL feature definition** the pipeline trained on, so training and serving cannot drift apart.

---

## Quick start

```bash
python run_app.py
```

One command, on Windows, macOS or Linux. It:

1. creates a virtual environment and installs dependencies (first run only)
2. builds the synthetic demo dataset (~9 s)
3. **builds the PaySim run if its CSV is in `dataset/`** (~8 min once, cached afterwards)
4. reports whether the local copilot is available
5. opens the console at `http://localhost:8501`

| Option | Effect |
|---|---|
| `--refresh` | Rebuild the demo dataset |
| `--skip-paysim` | Don't build PaySim even if the CSV is present |
| `--test` | Install test tools and run the suite first |
| `--port 8502` / `--no-browser` | Serve elsewhere / headless |

### 1. Get the PaySim data (free)

Download **[Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)** from Kaggle (free account), unzip it and put the CSV in `dataset/`. Any file name works: the pipeline finds it by its header. Or build it directly:

```bash
python -m src.paysim                       # bronze → contract → silver → models → gold → evaluation
python -m src.paysim --evaluate-only       # re-run only the evaluation
python -m src.paysim --source other.csv --mode score --models data/paysim/models --out data/uploads/other
```

### 2. Turn on the local copilot (optional, free)

```bash
# install Ollama from https://ollama.com, then:
ollama pull qwen2.5:3b
```

The console finds it automatically. You can set `OLLAMA_MODEL` to use another installed model, `OLLAMA_HOST` for a different local port, or `OLLAMA_DISABLED=1` to force the deterministic fallbacks.

### 3. Or run everything in containers

```bash
docker compose up -d --build          # console :8501 · API :8000 · Ollama :11434
docker compose run --rm ollama-pull   # download the model into the Ollama volume (once)
docker compose run --rm paysim        # build the PaySim run from ./dataset
```

<details>
<summary><b>Make targets and manual setup</b></summary>

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

make demo      # synthetic retail ledger → controls → triage
make paysim    # PaySim medallion run
make app       # Streamlit console :8501
make api       # FastAPI :8000 (OpenAPI docs at /docs)
make test      # 248 tests, fixtures only, under two minutes
make lint      # ruff
```

Without `make`, run the command after each target in the [Makefile](Makefile), or use `./run.sh [--paysim] [--app]`.

</details>

---

## Bring your own data

Upload a file on **Your Data**, or put a large one in `dataset/` and ingest it from disk.

- **PaySim-shaped files** go through the full medallion pipeline. They are scored with the trained models, or used to train new ones if they carry `isFraud`.
- **Any other transaction table** needs only an account, a timestamp and an amount column, under any names. Headers such as `Customer No`, `Posting Date` and `Trans Amount` are mapped automatically, and every field can be overridden. Mixed timestamp formats, invalid rows and duplicate IDs are handled with warnings.
- **Labels are optional.** A 0/1 column such as `Is Fraud` unlocks precision, recall and the Model Lab.
- **Files stay on your machine**, under `data/uploads/`. They can be deleted from the *Your datasets* tab.

---

## API

```bash
uvicorn src.api:app --port 8000     # interactive docs at http://localhost:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service, model and copilot status |
| `GET /datasets` · `/datasets/{id}/metrics` · `/datasets/{id}/quality` | The registry, evaluation and data-contract results |
| `POST /score` | Score up to 10,000 raw PaySim-shaped transactions (schema-validated, unknown fields rejected) |
| `POST /query` | A plain-English question in; spec, SQL, summary and rows out |
| `POST /explain` | A case narrative for one transaction ID |

```bash
curl -s localhost:8000/score -H "content-type: application/json" -d '{"transactions": [{
  "step": 400, "type": "TRANSFER", "amount": 181000, "nameOrig": "C1305486145",
  "oldbalanceOrg": 181000, "newbalanceOrig": 0, "nameDest": "C553264065",
  "oldbalanceDest": 0, "newbalanceDest": 0}]}'
```

```json
{"risk_tier": "Critical", "triage_score": 100.0, "controls": ["Account Drain", "Recipient Not Credited"],
 "priority": true, "audit_reason": "CRITICAL (triage 100/100). Account drain: the payer's entire $181,000.00 ..."}
```

On the full ledger, `/query` answers in 0.5–3 s, and `/score` handles 1,000 transactions in about 0.4 s.

---

## Quality

**248 tests, all offline, under two minutes.** They need no downloads: fixtures generate the retail ledger and a PaySim-shaped sample in temp directories, and the local model is mocked.

| Suite | Tests | What it proves |
|---|---:|---|
| `test_pipeline.py` | 53 | Controls fire exactly at their boundaries, duplicate-ID safety, NaN-safe scoring, atomic writes, byte-identical re-runs |
| `test_query_engine.py` | 39 | Prompt parsing for both control packs, strict validation, injection-safe SQL, explanations for empty results |
| `test_console.py` | 39 | **Every page renders headlessly against every kind of dataset** (demo, PaySim, upload); lineage DOT validity; briefing caveats |
| `test_llm.py` | 27 | Local-only host policy, parser-first routing, grounding of invented values, streaming and fallbacks |
| `test_paysim.py` | 27 | Medallion stages, the contract blocking bad loads, the time split, cache hits, train/serve parity, source discovery |
| `test_ui.py` | 20 | Filter semantics, every chart in both themes, selection sync, HTML escaping |
| `test_schema.py` | 16 | File formats, header mapping, messy timestamps, label coercion |
| `test_simulate.py` | 15 | The baseline scenario reproduces the pipeline exactly; every lever moves results the right way |
| `test_api.py` | 12 | Request validation, scoring, queries, explanations and error codes |

The CI pipeline runs ruff, the suite on Python 3.10–3.13, and a Docker build with an API health check. Pre-commit runs the same lint locally.

---

## Project structure

```
├── app.py                     # Streamlit console: bootstrap + navigation
├── run_app.py                 # one-command launcher (any OS)
├── src/
│   ├── paysim/                # medallion pipeline: ingest, transform (SQL), models, serve, simulate, sample
│   ├── api.py                 # FastAPI service
│   ├── llm.py                 # local Ollama client: NLQ routing, grounding, briefings, narratives
│   ├── query_engine.py        # prompt → validated QuerySpec → DuckDB SQL
│   ├── quality.py             # data contracts
│   ├── evaluation.py          # bootstrap CIs, curves, calibration, capacity, importance
│   ├── packs.py               # control packs (retail, mobile money): the engine is metadata-driven
│   ├── registry.py            # dataset discovery: demo, PaySim, uploads
│   └── generate_data.py · schema.py · rules.py · model.py · pipeline.py · simulate.py   # retail engine
├── ui/
│   ├── views/                 # one module per page
│   ├── context.py             # dataset loading, sidebar, shared state
│   ├── charts.py · lab_charts.py · components.py · theme.py · filters.py · state.py
├── tests/                     # 248 tests across nine suites
├── docs/                      # screenshots, model card
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml · .github/workflows/ci.yml
└── data/ · dataset/           # generated artefacts and raw downloads (gitignored)
```

---

## Limitations and next steps

- **PaySim is simulated.** Its absolute numbers describe the method, not production performance. The behaviour-only benchmark is the figure to quote.
- **The mule fan-in control is weak on PaySim** (0.06% precision). Recipients in the simulator rarely behave like real mule accounts. Graph features over payer-recipient networks are the natural next step.
- **Feedback loop.** Analyst dispositions from the case queue could train a supervised re-ranker, and drift monitoring could trigger threshold recalibration.
- **Governance.** The What-If lab and model card are built for SR 11-7-style model-risk review; sign-off workflows would sit on top.

---

## License

Released under the [MIT License](LICENSE).
