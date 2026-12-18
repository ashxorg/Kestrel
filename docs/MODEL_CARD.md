# AI report - mobile money fraud check (version 1.0.0)

Created 2026-12-18T18:28:57Z by the PaySim steps, version 2.0.0.

## What it is for
Putting mobile money payments in order of fraud risk so staff review the riskiest first. The scores help a person decide - they never replace that decision.

## The data it learned from
- Data: PaySim mobile money (6,362,620 payments)
- The AI learns on the earliest days, its settings are tuned on the next days, and it is tested on the last days, which it has never seen.
- Learning days: hours 1-300 · 4,073,650 payments · 3,401 fraud (0.084%)
- Tuning days: hours 301-360 · 1,112,407 payments · 616 fraud (0.055%)
- Test days: hours 361-743 · 1,176,563 payments · 4,196 fraud (0.357%)

## Results on the test days

*Alerts that were fraud* = of the payments flagged, the share that really were fraud (precision). *Fraud caught* = of all the fraud, the share that was flagged (recall). *Overall score* balances the two (F1).

| Approach | Alerts that were fraud | Fraud caught | Overall score | Alerts | Fraud money caught |
|---|---:|---:|---:|---:|---:|
| Existing bank flag | 100.0% | 0.3% | 0.006 | 13 | 1.1% |
| Fixed rules | 4.3% | 99.7% | 0.082 | 97,323 | 100.0% |
| Unusual-activity detector | 17.8% | 45.2% | 0.255 | 10,658 | 85.0% |
| AI model (no balance data) | 76.1% | 38.1% | 0.508 | 2,101 | 78.8% |
| AI fraud model | 100.0% | 99.4% | 0.997 | 4,169 | 98.8% |
| Combined score | 100.0% | 99.6% | 0.998 | 4,181 | 100.0% |

## Why the results look so good
- With balance information the AI scores 1.0000 out of 1 (PR-AUC); without it, 0.5429.
- The "account emptied" rule on its own: 100.0% of its alerts were fraud and it caught 97.1% of fraud. In this example data the balances almost give fraud away; real bank data won't. Treat the results without balance information as the realistic estimate.
- The AI without balance information: 76.1% of its alerts were fraud and it caught 38.1% of fraud (overall score 0.508) - the cautious benchmark.

## Things to keep in mind
- PaySim is made-up example data; the numbers show how the method works, not how it would do at a real bank.
- There was 4.27x more fraud in the test days than the learning days; the AI's chances are tuned to the learning days.
- Information about the receiver only uses earlier payments (and the same hour), never the future.
- The combined score sends 4,181 cases for review in the test days.
