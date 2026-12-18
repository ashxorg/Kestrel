"""
Deterministic synthetic banking transaction generator.

Produces a realistic 30-day ledger of card / digital / branch activity for a
book of retail and small-business accounts, then injects *labelled* anomalies
so every downstream control (SQL rules, ML detector, combined triage) can be
benchmarked against ground truth.

Injected anomaly families (~2.5% of rows in total)
---------------------------------------------------
velocity_spike   4-7 transactions from one account inside a 10-minute window
                 (card-testing / account-takeover drain pattern).
amount_outlier   a single transaction at 3x-8x the account's typical spend.
structuring      3-5 cash/branch transactions between $9,000 and $9,999 inside
                 24 hours (threshold splitting to stay under the $10k CTR/LCTR
                 reporting line).
foreign_channel  *subtle* account-takeover signal: a domestic-only customer
                 suddenly transacts in an offshore jurisdiction, through a
                 channel they never use, in the middle of the night, at only
                 1.4x-2.8x their normal amount. No single static rule fires,
                 which is exactly where the unsupervised model adds lift.

Realistic noise (labelled *normal*) is deliberately included so the static
rules are not trivially perfect: legitimate transit-tap bursts, business
accounts with large invoices near $10k, occasional one-off foreign online
purchases, and genuine travellers.

Usage
-----
    python -m src.generate_data                # writes data/transactions.parquet
    python -m src.generate_data --seed 7 --out data/alt.parquet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEED = 42
N_ACCOUNTS = 1_000
N_TXNS = 50_000
N_DAYS = 30
START_DATE = pd.Timestamp("2026-11-01 00:00:00")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUT = DATA_DIR / "transactions.parquet"

# Number of injected anomaly episodes / transactions per family.
N_VELOCITY_EPISODES = 75          # x 4-7 txns each  (~410 rows)
N_AMOUNT_OUTLIERS = 340           # 1 txn each
N_STRUCTURING_EPISODES = 60       # x 3-5 txns each  (~240 rows)
N_FOREIGN_CHANNEL = 260           # 1 txn each
N_LEGIT_BURSTS = 25               # normal 4-txn transit bursts (rule false positives)

NORMAL_AMOUNT_SIGMA = 0.45        # log-normal dispersion around account median

OUTPUT_COLUMNS = [
    "txn_id",
    "account_id",
    "timestamp",
    "amount",
    "merchant_category",
    "country",
    "channel",
    "is_foreign",
    "ground_truth_anomaly",
    "anomaly_type",
]

ANOMALY_TYPES = ["velocity_spike", "amount_outlier", "structuring", "foreign_channel"]

HOME_COUNTRIES = np.array(["CA", "US"])
TRAVEL_COUNTRIES = np.array(["US", "CA", "GB", "FR", "MX", "IT", "JP", "DE"])
OFFSHORE_COUNTRIES = np.array(["KY", "PA", "MT", "CY", "AE", "HK", "BZ", "SC"])

RETAIL_CHANNELS = np.array(["POS", "Online", "Mobile", "ATM"])
BUSINESS_CHANNELS = np.array(["POS", "Online", "Mobile", "Wire", "Branch"])

CHANNEL_TO_MERCHANTS = {
    "POS": ["Grocery", "Restaurants", "Fuel", "Retail", "Healthcare", "Entertainment"],
    "Online": ["Retail", "Electronics", "Travel", "Entertainment", "Utilities"],
    "Mobile": ["Restaurants", "Retail", "Utilities", "Entertainment", "P2P Transfer"],
    "ATM": ["Cash Withdrawal"],
    "Wire": ["Wire Transfer"],
    "Branch": ["Cash Deposit", "Cash Withdrawal"],
}

# Relative likelihood of a legitimate transaction occurring in each hour (0-23).
HOUR_WEIGHTS = np.array(
    [0.2, 0.1, 0.05, 0.05, 0.05, 0.15, 0.4, 0.9, 1.3, 1.4, 1.5, 1.7,
     2.0, 1.8, 1.5, 1.4, 1.5, 1.8, 2.0, 1.8, 1.4, 1.0, 0.7, 0.4]
)
HOUR_PROBS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()


@dataclass(frozen=True)
class AccountBook:
    """Static per-account behavioural profile."""

    account_id: np.ndarray
    is_business: np.ndarray
    median_amount: np.ndarray
    mean_amount: np.ndarray
    home_country: np.ndarray
    foreign_rate: np.ndarray
    channel_probs: list[np.ndarray]
    channels: list[np.ndarray]
    activity: np.ndarray


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _build_accounts(rng: np.random.Generator, n_accounts: int) -> AccountBook:
    """Create retail (92%) and small-business (8%) account profiles."""
    is_business = rng.random(n_accounts) < 0.08

    median_amount = np.where(
        is_business,
        np.clip(rng.lognormal(np.log(1_500), 0.45, n_accounts), 400, 3_500),
        np.clip(rng.lognormal(np.log(55), 0.6, n_accounts), 8, 600),
    )
    mean_amount = median_amount * np.exp(NORMAL_AMOUNT_SIGMA**2 / 2)

    home_country = rng.choice(HOME_COUNTRIES, size=n_accounts, p=[0.65, 0.35])

    # 15% of customers are genuine travellers with a 5-20% foreign spend share.
    traveller = rng.random(n_accounts) < 0.15
    foreign_rate = np.where(traveller, rng.uniform(0.05, 0.20, n_accounts), 0.0)

    channel_probs, channels = [], []
    for biz in is_business:
        chans = BUSINESS_CHANNELS if biz else RETAIL_CHANNELS
        # Concentrated Dirichlet -> each customer has a clear "usual" channel mix.
        probs = rng.dirichlet(np.full(len(chans), 0.8))
        channels.append(chans)
        channel_probs.append(probs)

    activity = rng.gamma(shape=2.0, scale=1.0, size=n_accounts) + 0.3
    account_id = np.array([f"ACC{i:05d}" for i in range(1, n_accounts + 1)])

    return AccountBook(
        account_id=account_id,
        is_business=is_business,
        median_amount=median_amount,
        mean_amount=mean_amount,
        home_country=home_country,
        foreign_rate=foreign_rate,
        channel_probs=channel_probs,
        channels=channels,
        activity=activity,
    )


def _day_range(lo: int, n_days: int, tail: int = 0) -> tuple[int, int]:
    """Clamp a [lo, n_days - tail) day range so short simulations never produce lo >= hi."""
    hi = max(n_days - tail, 1)
    return min(lo, hi - 1), hi


def _sample(rng: np.random.Generator, pool: np.ndarray, n: int) -> np.ndarray:
    """Sample without replacement, capped at the pool size (tiny account books)."""
    return rng.choice(pool, size=min(n, len(pool)), replace=False)


def _random_daytime(rng: np.random.Generator, n: int, n_days: int,
                    min_day: int = 0) -> np.ndarray:
    """Draw `n` timestamps (as seconds from START_DATE) with a diurnal profile."""
    day = rng.integers(*_day_range(min_day, n_days), n)
    hour = rng.choice(24, size=n, p=HOUR_PROBS)
    sec_in_hour = rng.integers(0, 3_600, n)
    return day * 86_400 + hour * 3_600 + sec_in_hour


def _merchant_for(rng: np.random.Generator, channel: str) -> str:
    options = CHANNEL_TO_MERCHANTS[channel]
    return options[rng.integers(len(options))]


def _record(account: str, seconds: float, amount: float, merchant: str,
            country: str, channel: str, home: str, label: int,
            anomaly_type: str) -> dict:
    return {
        "account_id": account,
        "seconds": int(seconds),
        "amount": round(float(amount), 2),
        "merchant_category": merchant,
        "country": country,
        "channel": channel,
        "is_foreign": int(country != home),
        "ground_truth_anomaly": label,
        "anomaly_type": anomaly_type,
    }


# --------------------------------------------------------------------------- #
# Normal behaviour
# --------------------------------------------------------------------------- #
def _normal_transactions(rng: np.random.Generator, book: AccountBook, n_normal: int,
                         n_days: int) -> list[dict]:
    n_accounts = len(book.account_id)

    # Every account transacts at least 8 times (fewer for tiny simulations); the
    # rest is activity-weighted.
    base = np.full(n_accounts, min(8, n_normal // n_accounts))
    extra = rng.multinomial(n_normal - base.sum(), book.activity / book.activity.sum())
    counts = base + extra

    rows: list[dict] = []
    for i in range(n_accounts):
        n = counts[i]
        acct, home = book.account_id[i], book.home_country[i]
        seconds = _random_daytime(rng, n, n_days)
        amounts = book.median_amount[i] * rng.lognormal(0.0, NORMAL_AMOUNT_SIGMA, n)
        chans = rng.choice(book.channels[i], size=n, p=book.channel_probs[i])

        # Foreign activity: travellers spend abroad; ~1 in 200 domestic customers'
        # transactions is a one-off foreign online purchase (benign ML noise).
        is_foreign = rng.random(n) < book.foreign_rate[i]
        oneoff_foreign = (~is_foreign) & (rng.random(n) < 0.005)

        for j in range(n):
            ch = str(chans[j])
            amt = amounts[j]
            if ch == "ATM":
                amt = max(20.0, round(amt / 20.0) * 20.0)  # ATM dispenses $20 notes

            if is_foreign[j]:
                foreign_opts = TRAVEL_COUNTRIES[TRAVEL_COUNTRIES != home]
                country = str(rng.choice(foreign_opts))
                ch = "POS" if ch in ("Wire", "Branch") else ch
            elif oneoff_foreign[j]:
                foreign_opts = TRAVEL_COUNTRIES[TRAVEL_COUNTRIES != home]
                country, ch = str(rng.choice(foreign_opts)), "Online"
            else:
                country = home

            rows.append(_record(acct, seconds[j], amt, _merchant_for(rng, ch),
                                country, ch, home, 0, "none"))
    return rows


def _legit_bursts(rng: np.random.Generator, book: AccountBook, n_bursts: int,
                  n_days: int) -> list[dict]:
    """Benign rapid-fire activity (transit taps, parking, coffee) -> rule false positives."""
    rows: list[dict] = []
    accts = _sample(rng, np.where(~book.is_business)[0], n_bursts)
    for i in accts:
        acct, home = book.account_id[i], book.home_country[i]
        start = rng.integers(*_day_range(1, n_days)) * 86_400 + rng.integers(7, 20) * 3_600
        offsets = np.sort(rng.uniform(0, 480, 4))
        for off in offsets:
            amt = rng.uniform(2.5, 9.0)
            merchant = str(rng.choice(["Transit", "Restaurants", "Retail"]))
            rows.append(_record(acct, start + off, amt, merchant, home, "POS", home, 0, "none"))
    return rows


# --------------------------------------------------------------------------- #
# Anomaly injection
# --------------------------------------------------------------------------- #
def _inject_velocity(rng: np.random.Generator, book: AccountBook, n_episodes: int,
                     n_days: int) -> list[dict]:
    rows: list[dict] = []
    accts = _sample(rng, np.arange(len(book.account_id)), n_episodes)
    for i in accts:
        acct, home = book.account_id[i], book.home_country[i]
        size = int(rng.integers(4, 8))
        start = rng.integers(*_day_range(2, n_days)) * 86_400 + rng.integers(0, 86_400 - 900)
        offsets = np.sort(rng.uniform(0, 540, size))  # all inside 9 minutes
        card_testing = rng.random() < 0.5
        for off in offsets:
            if card_testing:
                amt, ch = rng.uniform(1.0, 25.0), "Online"
            else:
                amt = book.median_amount[i] * rng.uniform(0.8, 2.0)
                ch = str(rng.choice(["Online", "Mobile", "POS"]))
            merchant = str(rng.choice(["Electronics", "Retail", "Entertainment"]))
            rows.append(_record(acct, start + off, amt, merchant, home, ch, home, 1,
                                "velocity_spike"))
    return rows


def _inject_amount_outliers(rng: np.random.Generator, book: AccountBook, n: int,
                            n_days: int) -> list[dict]:
    rows: list[dict] = []
    # Retail accounts only (a $20k business invoice is not an outlier signal).
    accts = _sample(rng, np.where(~book.is_business)[0], n)
    for i in accts:
        acct, home = book.account_id[i], book.home_country[i]
        # Late enough in the month that the account has an established baseline.
        seconds = _random_daytime(rng, 1, n_days, min_day=10)[0]
        amt = book.mean_amount[i] * rng.uniform(3.0, 8.0)
        ch = str(rng.choice(["POS", "Online"]))
        merchant = str(rng.choice(["Electronics", "Jewelry", "Travel", "Retail"]))
        rows.append(_record(acct, seconds, amt, merchant, home, ch, home, 1, "amount_outlier"))
    return rows


def _inject_structuring(rng: np.random.Generator, book: AccountBook, n_episodes: int,
                        n_days: int) -> list[dict]:
    rows: list[dict] = []
    accts = _sample(rng, np.arange(len(book.account_id)), n_episodes)
    for i in accts:
        acct, home = book.account_id[i], book.home_country[i]
        size = int(rng.integers(3, 6))
        start = rng.integers(*_day_range(1, n_days, tail=1)) * 86_400 + rng.integers(8, 12) * 3_600
        offsets = np.sort(rng.uniform(0, 20 * 3_600, size))  # inside 20 hours
        for off in offsets:
            amt = rng.uniform(9_000, 9_999)
            ch = str(rng.choice(["Branch", "ATM", "Wire"], p=[0.6, 0.2, 0.2]))
            merchant = "Wire Transfer" if ch == "Wire" else "Cash Deposit"
            rows.append(_record(acct, start + off, amt, merchant, home, ch, home, 1,
                                "structuring"))
    return rows


def _inject_foreign_channel(rng: np.random.Generator, book: AccountBook, n: int,
                            n_days: int) -> list[dict]:
    """Subtle account-takeover: offshore + unusual channel + 1-5am + modest uplift."""
    rows: list[dict] = []
    domestic_retail = np.where((book.foreign_rate == 0) & (~book.is_business))[0]
    accts = _sample(rng, domestic_retail, n)
    for i in accts:
        acct, home = book.account_id[i], book.home_country[i]
        # Pick the channel this customer is *least* likely to use.
        usual = book.channel_probs[i]
        ch = str(book.channels[i][int(np.argmin(usual))])
        if ch == "ATM":
            ch = "Online"
        day = rng.integers(*_day_range(5, n_days))
        seconds = day * 86_400 + rng.integers(1, 5) * 3_600 + rng.integers(0, 3_600)
        amt = book.mean_amount[i] * rng.uniform(1.4, 2.8)
        country = str(rng.choice(OFFSHORE_COUNTRIES))
        merchant = str(rng.choice(["P2P Transfer", "Electronics", "Online Services"]))
        rows.append(_record(acct, seconds, amt, merchant, country, ch, home, 1,
                            "foreign_channel"))
    return rows


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def generate_transactions(seed: int = SEED, n_txns: int = N_TXNS,
                          n_accounts: int = N_ACCOUNTS, n_days: int = N_DAYS) -> pd.DataFrame:
    """Return a deterministic DataFrame of `n_txns` labelled transactions."""
    if n_accounts < 1 or n_days < 1 or n_txns < 1:
        raise ValueError("n_txns, n_accounts and n_days must all be >= 1.")
    rng = np.random.default_rng(seed)
    book = _build_accounts(rng, n_accounts)

    # Injection volumes are calibrated for 50k rows; scale them for other sizes so
    # the anomaly rate stays ~2.5% (used by tests on small, fast datasets).
    scale = n_txns / N_TXNS

    def n_of(base: int) -> int:
        return max(1, round(base * scale))

    anomalies = (
        _inject_velocity(rng, book, n_of(N_VELOCITY_EPISODES), n_days)
        + _inject_amount_outliers(rng, book, n_of(N_AMOUNT_OUTLIERS), n_days)
        + _inject_structuring(rng, book, n_of(N_STRUCTURING_EPISODES), n_days)
        + _inject_foreign_channel(rng, book, n_of(N_FOREIGN_CHANNEL), n_days)
    )
    bursts = _legit_bursts(rng, book, n_of(N_LEGIT_BURSTS), n_days)
    n_normal = n_txns - len(anomalies) - len(bursts)
    if n_normal < 0:
        raise ValueError(f"n_txns={n_txns} is too small for the injected anomalies "
                         f"({len(anomalies) + len(bursts)} rows); use at least 100.")
    normal = _normal_transactions(rng, book, n_normal, n_days)

    df = pd.DataFrame(normal + bursts + anomalies)
    df["timestamp"] = START_DATE + pd.to_timedelta(df.pop("seconds"), unit="s")
    df = df.sort_values(["timestamp", "account_id"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "txn_id", [f"TXN{i:07d}" for i in range(1, len(df) + 1)])

    df["timestamp"] = df["timestamp"].astype("datetime64[us]")
    df["is_foreign"] = df["is_foreign"].astype("int8")
    df["ground_truth_anomaly"] = df["ground_truth_anomaly"].astype("int8")
    return df[OUTPUT_COLUMNS]


def save_transactions(df: pd.DataFrame, out: Path = DEFAULT_OUT) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Generate synthetic bank transactions.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    df = generate_transactions(seed=args.seed)
    path = save_transactions(df, args.out)

    n_anom = int(df["ground_truth_anomaly"].sum())
    print(f"Generated {len(df):,} transactions across {df['account_id'].nunique():,} accounts "
          f"({df['timestamp'].min():%Y-%m-%d} -> {df['timestamp'].max():%Y-%m-%d})")
    print(f"Injected anomalies: {n_anom:,} ({n_anom / len(df):.2%})")
    for name, cnt in df.loc[df["anomaly_type"] != "none", "anomaly_type"].value_counts().items():
        print(f"  - {name:<16} {cnt:>5,}")
    shown = path.relative_to(DATA_DIR.parent).as_posix() if path.resolve().is_relative_to(DATA_DIR.parent) else path
    print(f"Saved -> {shown}")
    return df


if __name__ == "__main__":
    main()
