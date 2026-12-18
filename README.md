<div align="center">

# Fraud Check

### Finds risky payments fast, using simple rules and AI, and explains every decision in plain English.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-fast%20local%20database-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-AI%20models-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-9--page%20app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-scoring%20service-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-free%20private%20AI-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Tests](https://img.shields.io/badge/tests-249%20passing-2ea44f)](#how-we-know-it-works)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**6.36 million payments checked in about 4 minutes on an ordinary laptop** · **97,323 alerts cut to 4,181 cases (96% fewer)** · **99.6% of fraud still caught** · **runs entirely on your computer, free**

![Overview page](docs/screenshots/overview.png)

</div>

---

## What it does

Banks use **rules** to spot fraud, for example "flag any transfer over $200,000". Rules are easy to understand, but they raise far too many false alarms, and staff waste hours checking payments that are perfectly fine.

Fraud Check answers two simple questions:

1. **Does each rule actually catch fraud?**
2. **How much staff time does it waste?**

It then combines the rules with AI to give every payment a **risk score from 0 to 100**. It sorts payments into four **risk levels** and writes a **plain-English reason** for each flagged payment, including what to do next.

- **Works with real-sized data.** The main example is PaySim: 6.36 million mobile-money payments, free from Kaggle. There is also a smaller sample of bank-card data, and you can **upload your own file**.
- **Checks the data first.** 21 quality checks run before anything else, so bad data never produces misleading results.
- **Shows its working.** Every number links back to the payments behind it, and every search shows the exact database query it ran.
- **Private and free.** The optional AI assistant runs on your own computer through [Ollama](https://ollama.com/). There is no internet AI, no account and no cost.

### Useful for every role on a fintech data team

| Role | Where to look |
|---|---|
| **Data analyst** | *Ask a Question* lets you type a question in plain English and see the answer, with the exact query it ran. *Review List* exports work lists, and *Try Changes* shows what a rule change would do before it goes live. |
| **Data scientist** | *How Accurate?* tests on later days the AI has never seen, shows likely ranges for every result, and openly measures why the results look so good (see below). An [AI report](docs/MODEL_CARD.md) is written on every run. |
| **Data engineer** | *Data Checks* shows each step the data goes through, the quality checks that can stop a bad file, how long each step took, and a record of every run so it can be repeated. |
| **AI/ML engineer** | The same calculations are used for learning and for live scoring, so the two can't drift apart. The private AI assistant only rewords checked facts and drops any number it makes up. |
| **Software engineer** | 249 automated tests, automatic checks on every push (Python 3.10 to 3.13), tidy code checks, and an app that never shows an error dump to the user. |

---

## Results on PaySim

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a realistic, made-up record of 30 days of mobile-money payments: 6,362,620 payments, of which 8,213 are fraud.

To keep the test fair, the AI **learns from the first 12½ days**, its settings are **tuned on the next 2½ days**, and **every result below comes from the last 16 days, which it never saw**. That is 1,176,563 payments, 4,196 of them fraud. There was also 4.3× more fraud in the test days than in the learning days, so the test checks how the AI copes when things change.

**How to read the table:** *Alerts that were fraud* is how often an alert is right. *Fraud caught* is how much of all the fraud was found. A good approach scores high on both.

| Approach | Alerts that were fraud | Fraud caught | Cases to review | Fraud money caught |
|---|---:|---:|---:|---:|
| Existing bank flag (PaySim's own rule) | 100% | 0.3% | 13 | 1.1% |
| Fixed rules | 4.3% | 99.7% | 97,323 | 100% |
| Unusual-activity detector | 17.8% | 45.2% | 10,658 | 85.0% |
| AI model (no balance data) | 76.1% | 38.1% | 2,101 | 78.8% |
| AI fraud model | 100% | 99.4% | 4,169 | 98.8% |
| **Combined score (rules + AI)** | **100%** | **99.6%** | **4,181** | **99.99%** |

*How Accurate?* also shows a likely range for every result.

| What it means for the business (test days) | |
|---|---|
| Cases to review | **97,323 rule alerts become 4,181 cases** (95.7% fewer) |
| Staff time | **7,762 hours saved in 16 days**, about **177,500 hours a year** at 5 minutes per case |
| Fraud money in those cases | **$6.57 billion**, 99.99% of all the fraud money in the test days |
| Risk levels (all payments) | Critical 8,150 · High 14 · Medium 150,395 · Low 6,204,061 |

### Why the results look almost perfect, and what to expect in real life

Results this good are a warning sign. In PaySim, fraud almost always **empties the sender's whole balance**, so the balance information nearly gives the answer away. Real bank data won't be this easy. The project measures this openly rather than hiding it:

| Test | Overall score (0 to 1) |
|---|---:|
| AI that can see account balances | 1.0000 |
| **AI that can't see balances** (only amount, payment type, time of day and the receiver's recent activity) | **0.5429** |
| The "account emptied" rule on its own | right 100% of the time, catches 97% of fraud |

**Treat the "no balance data" results as the realistic expectation for a real bank.** Even then, the AI's alerts are right 76% of the time, about 18× as often as the fixed rules. The Overview page, the AI report and the AI assistant all point this out.

### Which rules are worth keeping

| Rule (test days) | Alerts | Alerts that were fraud | Fraud caught |
|---|---:|---:|---:|
| Account emptied: the sender's whole balance leaves in one transfer or withdrawal | 4,073 | 100% | 97.1% |
| Money never arrived: money left the sender, but the receiver's balance never went up | 2,157 | 97.3% | 50.0% |
| Large transfer: over $200,000 | 78,062 | 1.8% | 34.1% |
| Possible money mule: one account receives 3 or more payments within 24 hours | 20,273 | 0.06% | 0.3% |

The large-transfer rule causes **80% of all alerts, and fewer than 2 in 100 are fraud**. The *Try Changes* page shows what raising its limit would do to the workload and to the fraud caught, before anyone changes anything for real.

<details>
<summary><b>Second example: sample bank-card data (50,000 payments)</b></summary>

A made-up 30 days of card payments and transfers, the same every time it is created, with 1,258 planted problems: bursts of payments, unusually large amounts, payments split to stay under $10,000, and quiet account takeovers. It is ready in about 9 seconds and is used by the automated tests.

| Approach | Alerts that were fraud | Fraud caught | Cases |
|---|---:|---:|---:|
| Fixed rules | 76.6% | 78.2% | 1,284 |
| Unusual-activity detector | 65.5% | 65.1% | 1,250 |
| **Combined score** | **94.0%** | **79.6%** | **1,066** |

The fixed rules catch only 2.3% of account takeovers; the combined score catches 98.1%. It also removes 271 of the rules' 300 false alarms from the top of the list.

</details>

---

## The app

Nine pages, chosen from a bar at the top. It comes in a dark look and a light look, and every page works with every set of data. Risk levels use both colour **and** shape (◆ Critical · ▲ High · ● Medium · ■ Low), so they are clear for colour-blind users too.

| Page | What you can do there |
|---|---|
| **Overview** | The key numbers, findings written out for you, a risk map you can select from, which rules fire most, and which approach works best |
| **Ask a Question** | Type a question in plain English and get the matching payments, a short summary and charts |
| **Review List** | Every flagged payment, riskiest first, with the reason it was flagged and a written case summary; download as a spreadsheet |
| **Account Lookup** | Everything about one account: its full history, what is unusual about it, and the payment being reviewed |
| **How Accurate?** | How the AI was tested, how often it is right, likely ranges, and how well each rule works |
| **Try Changes** | Move the settings and instantly see the workload, the fraud caught and the staff hours; save ideas and compare them |
| **Data Checks** | The steps the data goes through, quality check results, timings, a run record, and what each column means |
| **AI Assistant** | A short summary for managers, answers to your questions, and case write-ups, from the private AI on your computer |
| **Your Data** | Upload your own payments file; it then appears on every page |

<table>
<tr>
<td width="50%"><img src="docs/screenshots/model_lab.png" alt="How Accurate?"/><br/><b>How Accurate?</b> A fair test on unseen days, with likely ranges and an honest look at why the scores are so high.</td>
<td width="50%"><img src="docs/screenshots/pipeline.png" alt="Data Checks"/><br/><b>Data Checks:</b> every step, the number of payments at each one, timings and quality checks.</td>
</tr>
<tr>
<td><img src="docs/screenshots/investigate.png" alt="Ask a Question"/><br/><b>Ask a Question:</b> "critical transfers above $1m", answered across 6.36 million payments.</td>
<td><img src="docs/screenshots/copilot.png" alt="AI Assistant"/><br/><b>AI Assistant:</b> a summary for managers, written by a small AI running on the laptop.</td>
</tr>
<tr>
<td><img src="docs/screenshots/entity.png" alt="Account Lookup"/><br/><b>Account Lookup:</b> an account's history, what stands out, and the case write-up.</td>
<td><img src="docs/screenshots/what_if.png" alt="Try Changes"/><br/><b>Try Changes:</b> see the effect of a rule change before making it.</td>
</tr>
<tr>
<td><img src="docs/screenshots/your_data.png" alt="Your Data"/><br/><b>Your Data:</b> upload any payments file; columns are matched for you.</td>
<td><img src="docs/screenshots/light_mode.png" alt="Light look"/><br/><b>Light look</b>, with charts redrawn to suit it.</td>
</tr>
</table>

### Ask questions in plain English

| Question (PaySim) | What you get |
|---|---|
| `critical transfers above $1m` | 1,345 payments, plus the query that found them |
| `top 10 recipients by money-mule alerts` | A ranked chart of receiving accounts; one click opens Account Lookup |
| `withdrawals where the money never arrived` | 1,602 payments where the receiver's balance never went up |
| `compare rules vs AI` | How often each approach is right and how much fraud it catches, worked out for your question |
| `emptied accounts that were missed` | No payments at all, and that empty result is the answer |

Your question is never run directly against the data. It is first turned into a short, checked list of conditions, and only then into a database query. The AI is asked only when the basic search can't understand the question, and its answer goes through the same checks. Any date, account or number that wasn't in your question is thrown away.

### Private AI assistant: free, and nothing leaves your computer

The assistant uses [Ollama](https://ollama.com/), a free app, with the small `qwen2.5:3b` AI (about 2 GB, no graphics card needed). Nothing leaves your computer: the app refuses to talk to any AI that isn't on your machine unless you deliberately allow it.

- **It can't make things up.** For summaries, the project writes the checked facts itself and the AI only rewords them in plain English.
- **Fast and consistent.** Answers appear word by word, the AI is warmed up when the page opens, and the same question gets the same answer.
- **Works without the AI.** If Ollama isn't running, every feature gives a simpler ready-made answer instead.

---

## How it works

```mermaid
flowchart LR
    subgraph In["Your data"]
        P["PaySim file<br/>6.36M payments"]
        U["Your upload<br/>CSV / TSV / Parquet"]
        G["Sample bank<br/>data"]
    end
    subgraph Steps["The steps"]
        B["1. Read in<br/>raw copy, rows numbered"]
        DC{{"2. Quality checks<br/>21 checks"}}
        S["3. Clean up + rules<br/>add details, apply rules"]
        M["4. AI<br/>learns fraud patterns"]
        GO["5. Risk scores<br/>risk level + reason"]
        E["6. Accuracy test<br/>on unseen days"]
    end
    subgraph Out["Where you see it"]
        C["The app<br/>9 pages"]
        A["Scoring service<br/>for other systems"]
        L["Private AI assistant<br/>on your computer"]
    end
    P & U --> B --> DC --> S --> M --> GO --> E
    G --> S
    GO & E --> C & A
    L -. checked facts only .-> C & A
```

1. **Read in.** The file is copied in as-is and every row gets a number, so any result can be traced back to its source line.
2. **Quality checks.** 21 checks look for blank values, impossible amounts, unknown payment types and balances that don't add up. A failed check stops everything; a warning is just reported. The one warning today is real: in PaySim, the sender's balance doesn't add up on 39% of rows, a known quirk of the example data.
3. **Clean up and apply the rules.** Useful details are added (for example, how many payments the receiver got in the last 24 hours), and the four rules are applied.
4. **The AI learns.** It learns what fraud looks like from the earliest days only.
5. **Risk scores.** Every payment gets a score from 0 to 100. If a rule was broken, the score mixes how badly it was broken with the AI's view; if not, it is based on the AI alone, slightly discounted. Scores of 85 and above are Critical, 65 and above High, and 40 and above Medium.
6. **Accuracy test.** The results are measured on the later days the AI never saw.

Every flagged payment gets a reason a reviewer can file as-is:

> *CRITICAL risk (score 100/100). Account emptied: the sender's whole $181,000.00 balance left in one transfer; Money never arrived: receiver C553264065 never received the $181,000.00; AI fraud score 100/100. Next step: Freeze outgoing payments and pass to the fraud team within the hour; consider reporting it to the authorities.*

<details>
<summary><b>For technical readers</b></summary>

- **Data handling.** DuckDB processes data out of core with a 1.5 GB memory cap, spilling to disk. Scoring streams 400k-row batches into Parquet, and the full ledger is never held in pandas. The layers are bronze, silver and gold Parquet with atomic writes.
- **Caching and repeatability.** A SHA-256 fingerprint of the source file plus a settings hash lets the pipeline skip unchanged steps (`--force` rebuilds, `--evaluate-only` re-runs only the evaluation). `manifest.json` records the hashes, library versions, and rows and seconds for each step.
- **Modelling.**
  - Out-of-time split by simulation hour: train up to step 300, validate up to 360, test after that.
  - 10% negative sampling with an exact prior correction, so the probabilities stay calibrated (test Brier score 0.00001).
  - Two HistGradientBoosting models: all 21 features, and the 12 behavioural features as the leakage-safe benchmark. An Isolation Forest gives an unsupervised view.
  - Combined score: `0.6 × rule severity + 0.4 × model` when a rule fires; `0.9 × model` otherwise.
- **Evaluation.** Precision, recall and F1 come with 2,000-resample bootstrap 95% intervals. Also reported: PR and ROC curves, calibration, review-capacity curves, permutation importance, and a leakage ablation (PR-AUC 1.0000 with balance fields vs 0.5429 without; ROC-AUC 0.976).
- **No training/serving skew.** The API scores raw transactions with the same SQL feature definitions the models were trained on. Recipient features use only past and same-hour activity.
- **Question parsing.** A deterministic parser produces a typed `QuerySpec`, which is checked against an allow-list and compiled to SQL with escaped literals. The local model is used only as a fallback, and its JSON output goes through the same validator plus grounding.

</details>

---

## Getting started

```bash
python run_app.py
```

One command, on Windows, macOS or Linux. It:

1. sets up everything it needs (first run only)
2. creates the sample bank data (about 9 seconds)
3. **prepares the PaySim data if its file is in the `dataset/` folder** (a few minutes the first time, instant after that)
4. tells you whether the private AI assistant is available
5. opens the app in your browser at `http://localhost:8501`

| Option | What it does |
|---|---|
| `--refresh` | Re-create the sample bank data |
| `--skip-paysim` | Don't prepare PaySim, even if its file is there |
| `--test` | Run the automated tests first |
| `--port 8502` / `--no-browser` | Use a different port / don't open a browser |

### 1. Get the PaySim data (free)

Download **[Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)** from Kaggle (free account), unzip it and put the CSV file in the `dataset/` folder. Any file name works, because the project recognises the file by its columns. Or prepare it yourself:

```bash
python -m src.paysim                       # every step, from reading in to the accuracy test
python -m src.paysim --evaluate-only       # redo only the accuracy test
python -m src.paysim --source other.csv --mode score --models data/paysim/models --out data/uploads/other
```

### 2. Turn on the private AI assistant (optional, free)

```bash
# install the free Ollama app from https://ollama.com, then:
ollama pull qwen2.5:3b
```

The app finds it automatically. You can set `OLLAMA_MODEL` to use another AI you have installed, `OLLAMA_HOST` for a different port on your computer, or `OLLAMA_DISABLED=1` to always use the ready-made answers.

<details>
<summary><b>Setting up by hand</b></summary>

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

make demo      # sample bank data → rules → risk scores
make paysim    # prepare the PaySim data
make app       # the app, on port 8501
make api       # the scoring service, on port 8000 (documentation at /docs)
make test      # 249 tests, no downloads needed, under two minutes
make lint      # tidy-code checks
```

Without `make`, run the command listed for each target in the [Makefile](Makefile), or use `./run.sh [--paysim] [--app]`.

</details>

---

## Use your own data

Upload a file on the **Your Data** page, or put a very large one in the `dataset/` folder and load it from there.

- **Any list of payments works.** It only needs columns for the account, the date and time, and the amount, whatever they are called. Common names such as `Customer No`, `Posting Date` and `Trans Amount` are matched for you, and you can change any match. Mixed date formats, broken rows and repeated IDs are handled, with a warning.
- **PaySim-style files** go through all the steps, either checked by the AI that is already trained or used to teach a new one (if the file says which payments were fraud).
- **Knowing the real fraud is optional.** If your file has a 0/1 column such as `Is Fraud`, you also get the accuracy results.
- **Your files stay on your computer**, in `data/uploads/`, and can be deleted from the *Your data* tab.

---

## Scoring service (for other systems)

Other programs can send payments to Fraud Check and get risk scores back.

```bash
uvicorn src.api:app --port 8000     # interactive documentation at http://localhost:8000/docs
```

| Address | What it does |
|---|---|
| `GET /health` | Is the service running, and is the AI available? |
| `GET /datasets` · `/datasets/{id}/metrics` · `/datasets/{id}/quality` | The available data, its accuracy results and its quality checks |
| `POST /score` | Score up to 10,000 PaySim-style payments (anything unexpected is rejected) |
| `POST /query` | Send a plain-English question; get the matching payments and a summary |
| `POST /explain` | Get a case write-up for one payment ID |

```bash
curl -s localhost:8000/score -H "content-type: application/json" -d '{"transactions": [{
  "step": 400, "type": "TRANSFER", "amount": 181000, "nameOrig": "C1305486145",
  "oldbalanceOrg": 181000, "newbalanceOrig": 0, "nameDest": "C553264065",
  "oldbalanceDest": 0, "newbalanceDest": 0}]}'
```

```json
{"risk_tier": "Critical", "triage_score": 100.0, "controls": ["Account emptied", "Money never arrived"],
 "priority": true, "audit_reason": "CRITICAL risk (score 100/100). Account emptied: the sender's whole $181,000.00 ..."}
```

Across all 6.36 million payments, a question is answered in 0.5 to 3 seconds, and 1,000 payments are scored in about 0.4 seconds.

---

## How we know it works

**249 automated tests, run on your computer in under two minutes, with no downloads.** They create their own sample data, and the AI is simulated.

| Test file | Tests | What it checks |
|---|---:|---|
| `test_pipeline.py` | 53 | Rules fire exactly at their limits, repeated IDs are handled, scores never break, re-runs give identical results |
| `test_query_engine.py` | 40 | Questions are understood for both kinds of data, unsafe input is rejected, and empty results are explained |
| `test_console.py` | 39 | **Every page opens correctly with every kind of data** (sample, PaySim, upload) |
| `test_llm.py` | 27 | The AI must be on this computer, made-up numbers are removed, and ready-made answers work |
| `test_paysim.py` | 27 | Each step, quality checks stopping bad files, the fair time split, skipping unchanged steps, finding the PaySim file |
| `test_ui.py` | 20 | Filters, every chart in both looks, and safe display of any text |
| `test_schema.py` | 16 | File types, column matching, messy dates |
| `test_simulate.py` | 15 | *Try Changes* matches the real results at the original settings, and every setting moves results the right way |
| `test_api.py` | 12 | The scoring service accepts good requests and rejects bad ones |

Every push runs the tidy-code checks and the tests on Python 3.10 to 3.13. The same checks can run on your computer before each commit.

---

## What's in the folder

```
├── app.py                     # the app: start-up and page menu
├── run_app.py                 # one command to set up and start everything
├── src/
│   ├── paysim/                # the PaySim steps: read in, rules, AI, scoring, Try Changes, sample file
│   ├── api.py                 # scoring service for other systems
│   ├── llm.py                 # private AI assistant (Ollama on this computer)
│   ├── query_engine.py        # plain-English question → checked conditions → database query
│   ├── quality.py             # data quality checks
│   ├── evaluation.py          # accuracy results and likely ranges
│   ├── packs.py               # the rules for each kind of data (bank cards, mobile money)
│   ├── registry.py            # finds the available data: sample, PaySim, uploads
│   └── generate_data.py · schema.py · rules.py · model.py · pipeline.py · simulate.py   # sample bank data
├── ui/
│   ├── views/                 # one file per page
│   └── context.py · charts.py · lab_charts.py · components.py · theme.py · filters.py · state.py
├── tests/                     # 249 automated tests
├── docs/                      # screenshots and the AI report
├── Makefile · pyproject.toml · .github/workflows/ci.yml
└── data/ · dataset/           # created results and downloaded files (not stored in git)
```

---

## Limits and next steps

- **PaySim is made-up data.** Its numbers show how the method works, not how it would do at a real bank. Quote the "no balance data" results.
- **The money-mule rule is weak on PaySim** (fewer than 1 in 1,000 alerts are fraud), because receiving accounts in the example data rarely behave like real mule accounts. Looking at networks of who pays whom is the natural next step.
- **Learning from reviewers.** Reviewers' decisions could be used to keep improving the order of the list, with automatic warnings when patterns change.
- **Sign-off.** *Try Changes* and the AI report are built for formal model reviews at banks; approval steps could be added on top.

---

## License

Released under the [MIT License](LICENSE).
