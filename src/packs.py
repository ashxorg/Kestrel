"""
Control packs: the per-domain metadata that lets one engine serve different ledgers.

A pack names the SQL controls a dataset carries, the entity an investigator pivots
on, the model score that drives triage, the behavioural signals worth showing,
and the vocabulary the prompt parser understands. The console, the query engine,
the simulator and the API all read packs instead of hard-coding column names.

    retail        synthetic retail/small-business ledger (velocity, amount, structuring)
    mobile_money  PaySim-style mobile-money ledger (drain, ledger breaks, large transfer, mule fan-in)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Control:
    key: str            # stable id used in query specs, e.g. "velocity"
    column: str         # 0/1 output column, e.g. "rule_velocity_spike"
    label: str          # short UI label
    alias: str          # per-entity aggregate column name in ranking queries
    rank_label: str     # plural phrase for summaries, e.g. "velocity spikes"
    description: str    # one-line control definition
    pattern: str        # regex fragment recognised in prompts


@dataclass(frozen=True)
class Signal:
    column: str
    label: str
    kind: str = "count"  # binary | ratio | pct | count | money


@dataclass(frozen=True)
class Pack:
    key: str
    name: str
    description: str
    controls: tuple[Control, ...]
    entity_column: str              # deep-dive / ranking pivot
    entity_label: str
    account_columns: tuple[str, ...]  # columns an account id in a prompt may refer to
    score_column: str               # model score blended into triage (0-100)
    score_label: str
    headline_control: str           # control key plotted as a rolling series
    signals: tuple[Signal, ...]
    category_label: str = "Merchant category"
    categories: dict[str, str] = field(default_factory=dict)  # prompt regex -> category value
    id_pattern: str = r"acc[-_ ]?\d{1,8}"

    # ---- convenience views -------------------------------------------------
    @property
    def rule_columns(self) -> list[str]:
        return [c.column for c in self.controls]

    @property
    def rule_labels(self) -> dict[str, str]:
        return {c.column: c.label for c in self.controls}

    def control(self, key: str) -> Control:
        for c in self.controls:
            if c.key == key:
                return c
        raise KeyError(key)

    @property
    def headline(self) -> Control:
        return self.control(self.headline_control)

    def normalise_id(self, token: str) -> str:
        """Canonicalise an account id typed in a prompt (retail: acc 563 -> ACC00563)."""
        import re

        if self.key == "retail":
            m = re.fullmatch(r"acc[-_ ]?(\d+)", token, re.I)
            if m:
                digits = m.group(1)
                return "ACC" + (digits.zfill(5) if len(digits) < 5 else digits)
        return token.upper() if self.key == "mobile_money" else token


RETAIL = Pack(
    key="retail",
    name="Retail banking ledger",
    description="Card, online and branch activity of retail and small-business accounts.",
    controls=(
        Control("velocity", "rule_velocity_spike", "Velocity", "velocity_spikes", "velocity spikes",
                "4+ transactions from one account inside any 10-minute window", r"velocit|rapid|burst"),
        Control("amount_outlier", "rule_amount_outlier", "Amount outlier", "amount_outliers",
                "amount outliers", "Amount > 3x the account's trailing 30-day average (min. 5 prior txns)",
                r"outlier|large amount|unusual amount|big amount"),
        Control("structuring", "rule_structuring", "Structuring", "structuring_hits", "structuring hits",
                "3+ transactions in [$9,000, $10,000) inside any 24-hour window", r"structur|smurf|split"),
    ),
    entity_column="account_id",
    entity_label="Account",
    account_columns=("account_id",),
    score_column="ml_anomaly_score",
    score_label="ML anomaly score",
    headline_control="structuring",
    signals=(
        Signal("ratio_to_account_avg", "Spend vs account typical (x)", "ratio"),
        Signal("txns_last_10m", "Transactions in last 10 min"),
        Signal("txns_last_24h", "Transactions in last 24h"),
        Signal("is_foreign", "Foreign transaction", "binary"),
        Signal("is_near_10k", "Near $10k threshold", "binary"),
        Signal("channel_rarity", "Channel rarity for account", "pct"),
        Signal("is_off_hours", "Off-hours timing", "binary"),
    ),
)

MOBILE_MONEY = Pack(
    key="mobile_money",
    name="Mobile-money ledger (PaySim)",
    description="Mobile-money payments, transfers and cash-outs between customers and merchants.",
    controls=(
        Control("drain", "rule_account_drain", "Account drain", "drain_hits", "account drains",
                "A transfer or cash-out that moves the payer's entire balance in one transaction",
                r"drain|empt(?:y|ied)|wipe|full balance|cleaned out"),
        Control("ledger_break", "rule_dest_not_credited", "Recipient not credited", "ledger_breaks",
                "ledger breaks", "Funds leave the payer but the customer recipient's balance never moves",
                r"not credited|ledger|reconcil|balance mismatch|unreconciled"),
        Control("large_transfer", "rule_large_transfer", "Large transfer", "large_transfers",
                "large transfers", "A single transfer above the $200,000 reporting threshold",
                r"large transfer|high[- ]value|big transfer|large|over 200k"),
        Control("mule", "rule_mule_fan_in", "Mule fan-in", "fan_in_hits", "mule fan-in alerts",
                "A recipient receives 3+ transfers or cash-outs inside any 24-hour window",
                r"mule|fan[- ]?in|funnel"),
    ),
    entity_column="counterparty_id",
    entity_label="Recipient account",
    account_columns=("account_id", "counterparty_id"),
    score_column="ml_fraud_score",
    score_label="Fraud model score",
    headline_control="drain",
    signals=(
        Signal("amount_to_balance", "Amount vs payer balance", "ratio"),
        Signal("orig_drained", "Payer balance drained", "binary"),
        Signal("dest_zero_both", "Recipient balance never moved", "binary"),
        Signal("dest_fanin_24h", "Recipient inflows in 24h"),
        Signal("dest_prior_txns", "Recipient prior activity"),
        Signal("log_amount", "Amount (log scale)", "count"),
        Signal("hour_of_day", "Hour of day"),
    ),
    category_label="Transaction type",
    categories={r"transfers?": "TRANSFER", r"cash[- ]?outs?|withdrawals?": "CASH_OUT",
                r"payments?": "PAYMENT", r"cash[- ]?ins?|deposits?": "CASH_IN", r"debits?": "DEBIT"},
    id_pattern=r"[CM]\d{5,12}",
)

PACKS: dict[str, Pack] = {p.key: p for p in (RETAIL, MOBILE_MONEY)}


def get_pack(key: str | None) -> Pack:
    """Return a pack by key; unknown or missing keys fall back to retail (older outputs)."""
    return PACKS.get(key or "retail", RETAIL)


def pack_for_metrics(metrics: dict) -> Pack:
    return get_pack(metrics.get("pack"))
