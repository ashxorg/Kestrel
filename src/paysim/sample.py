"""
Small PaySim-shaped generator for tests, CI and offline demos.

It reproduces the *structure* of PaySim (types, balances, hourly steps, fraud as
TRANSFER -> CASH_OUT drains, mule recipients, legitimate large transfers) so the
full mobile-money pipeline can run in seconds without the 470 MB Kaggle file.

    python -m src.paysim.sample --rows 60000 --out data/paysim_sample.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = np.array(["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"])
TYPE_P = np.array([0.35, 0.34, 0.22, 0.08, 0.01])


def make_sample(rows: int = 60_000, steps: int = 743, fraud_rate: float = 0.004, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_legit = int(rows * (1 - fraud_rate))
    step = np.sort(rng.integers(1, steps + 1, n_legit))
    typ = rng.choice(TYPES, n_legit, p=TYPE_P)
    amount = np.round(np.exp(rng.normal(np.where(typ == "TRANSFER", 12.4, 10.0), 1.1)), 2)
    amount = np.where(typ == "PAYMENT", np.round(amount / 12, 2), amount)
    old_o = np.round(amount * rng.uniform(0.2, 6.0, n_legit), 2)
    old_o = np.where(rng.random(n_legit) < 0.3, 0.0, old_o)          # PaySim: many zero-balance payers
    new_o = np.where(typ == "CASH_IN", old_o + amount, np.maximum(old_o - amount, 0.0))
    # a third of non-cash-in rows break the payer ledger, like PaySim
    new_o = np.where((typ != "CASH_IN") & (rng.random(n_legit) < 0.3), old_o, new_o)
    n_cust = max(50, n_legit // 3)
    dest_c = rng.integers(10_000, 10_000 + n_cust, n_legit)
    dest = np.where(typ == "PAYMENT", np.char.add("M", rng.integers(10**8, 10**9, n_legit).astype(str)),
                    np.char.add("C", dest_c.astype(str)))
    old_d = np.where(typ == "PAYMENT", 0.0, np.round(rng.uniform(0, 5e5, n_legit), 2))
    new_d = np.where(typ == "PAYMENT", 0.0, np.where(typ == "CASH_IN", np.maximum(old_d - amount, 0), old_d + amount))
    legit = pd.DataFrame({
        "step": step, "type": typ, "amount": amount,
        "nameOrig": np.char.add("C", rng.integers(10**8, 10**10, n_legit).astype(str)),
        "oldbalanceOrg": old_o, "newbalanceOrig": np.round(new_o, 2), "nameDest": dest,
        "oldbalanceDest": old_d, "newbalanceDest": np.round(new_d, 2), "isFraud": 0, "isFlaggedFraud": 0,
    })

    # Fraud: account takeover drains via TRANSFER to a mule, then CASH_OUT, spread over the whole month.
    n_pairs = max(4, int(rows * fraud_rate / 2))
    f_step = rng.integers(1, steps + 1, n_pairs)
    f_amt = np.round(np.minimum(np.exp(rng.normal(12.5, 1.3, n_pairs)), 10_000_000), 2)
    mules = np.char.add("C", rng.integers(10**9, 10**9 + max(3, n_pairs // 4), n_pairs).astype(str))
    drain = rng.random(n_pairs) < 0.97
    old_f = np.where(drain, f_amt, np.round(f_amt * rng.uniform(1.2, 3, n_pairs), 2))
    recipient_zero = rng.random(n_pairs) < 0.5
    frames = []
    for kind in ("TRANSFER", "CASH_OUT"):
        frames.append(pd.DataFrame({
            "step": f_step, "type": kind, "amount": f_amt,
            "nameOrig": np.char.add("C", rng.integers(10**8, 10**10, n_pairs).astype(str)),
            "oldbalanceOrg": old_f, "newbalanceOrig": np.where(drain, 0.0, np.round(old_f - f_amt, 2)),
            "nameDest": mules if kind == "TRANSFER"
            else np.char.add("C", rng.integers(10**8, 10**10, n_pairs).astype(str)),
            "oldbalanceDest": np.where(recipient_zero, 0.0, 1000.0),
            "newbalanceDest": np.where(recipient_zero, 0.0, np.round(1000.0 + f_amt, 2)),
            "isFraud": 1,
            "isFlaggedFraud": ((kind == "TRANSFER") & (f_amt > 5_000_000)).astype(int),
        }))
    df = pd.concat([legit, *frames], ignore_index=True)
    return df.sort_values("step", kind="stable").reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Write a small PaySim-shaped CSV")
    ap.add_argument("--rows", type=int, default=60_000)
    ap.add_argument("--out", default="data/paysim_sample.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    df = make_sample(args.rows, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows ({int(df['isFraud'].sum()):,} fraud) -> {args.out}")


if __name__ == "__main__":
    main()
