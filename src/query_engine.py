"""
Natural-language investigation queries -> transparent DuckDB SQL.

A deterministic, dependency-free parser turns analyst prompts such as

    "critical split payments above $9k"
    "payments abroad with risk score > 80"
    "top 10 accounts by payment bursts"
    "compare rules vs AI"

into a typed `QuerySpec`, which is compiled to a SQL statement and executed by
DuckDB against the scored transactions. The SQL shown to the user is *exactly*
the statement that produced the result, so every answer is auditable.

The vocabulary (controls, entity, model score, transaction categories) comes from
the dataset's control pack, so one engine serves the retail ledger and the PaySim
mobile-money ledger. Queries run against an in-memory frame or straight against a
Parquet file, so a 6M-row ledger is never loaded into memory; summaries are computed
in SQL over the full match set.

Safety: SQL is generated only from the typed spec. Numbers are emitted as floats,
tiers / rules / channels come from closed vocabularies, and free-text identifiers
(accounts, countries) must match a strict character whitelist.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from src.packs import RETAIL, Pack

TIERS = ["Critical", "High", "Medium", "Low"]
_META_RULES = {"ml_only": "flagged by AI only", "any_rule": "any rule broken"}


def rule_keys(pack: Pack = RETAIL) -> dict[str, str]:
    return {c.key: c.column for c in pack.controls}


def rule_names(pack: Pack = RETAIL) -> dict[str, str]:
    names = {c.key: c.rank_label for c in pack.controls}
    if pack.key == "retail":
        names["structuring"] = "split payments"
    return {**names, **_META_RULES}


def numeric_fields(pack: Pack = RETAIL) -> dict[str, str]:
    return {"amount": "amount", "triage": "triage_score", "ml": pack.score_column}


def rank_metrics(pack: Pack = RETAIL) -> dict[str, tuple[str, str]]:
    metrics = {c.key: (f"SUM({c.column})", c.rank_label) for c in pack.controls}
    metrics.update({
        "rule_hits": ("SUM(rule_count)", "rules broken"),
        "exceptions": ("SUM(is_exception)", "flagged payments"),
        "priority": ("SUM(priority_flag)", "Critical/High cases"),
        "triage": ("MAX(triage_score)", "highest risk score"),
        "amount": ("SUM(amount)", "total money"),
    })
    return metrics


RULE_KEYS = rule_keys(RETAIL)
RULE_NAMES = rule_names(RETAIL)
CHANNELS = {"online": "Online", "mobile": "Mobile", "pos": "POS", "atm": "ATM",
            "wire": "Wire", "branch": "Branch"}
NUMERIC_FIELDS = numeric_fields(RETAIL)
OPS = {">", ">=", "<", "<=", "="}
LABELS = {"confirmed", "false_positive", "missed"}
RANK_METRICS = rank_metrics(RETAIL)
COUNTRY_NAMES = {
    "cayman": "KY", "cayman islands": "KY", "panama": "PA", "malta": "MT", "cyprus": "CY",
    "uae": "AE", "dubai": "AE", "united arab emirates": "AE", "hong kong": "HK", "belize": "BZ",
    "seychelles": "SC", "canada": "CA", "united states": "US", "usa": "US", "america": "US",
    "uk": "GB", "united kingdom": "GB", "britain": "GB", "france": "FR", "mexico": "MX",
    "italy": "IT", "japan": "JP", "germany": "DE",
}
NO_MATCH_NOTE = "I couldn't pick out what to search for, so here are the riskiest flagged payments."
SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
MAX_TOP_N, MAX_LIMIT = 1_000, 5_000

EXAMPLE_PROMPTS = [
    "critical split payments above $9k",
    "payments abroad with risk score > 80",
    "top 10 accounts by payment bursts",
    "compare rules vs AI",
    "AI-only alerts in KY or PA at night",
    "false alarms from the unusually large amount rule",
]
MOBILE_EXAMPLE_PROMPTS = [
    "critical transfers above $1m",
    "top 10 recipients by money-mule alerts",
    "compare rules vs AI",
    "emptied accounts that were missed",
    "withdrawals where the money never arrived",
    "AI-only alerts at night",
]


def example_prompts(pack: Pack = RETAIL) -> list[str]:
    return MOBILE_EXAMPLE_PROMPTS if pack.key == "mobile_money" else EXAMPLE_PROMPTS


@dataclass
class QuerySpec:
    """Typed, validated representation of an investigation prompt."""

    intent: str = "filter"                      # filter | top_accounts | compare
    tiers: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    conditions: list[tuple[str, str, float]] = field(default_factory=list)
    foreign: bool | None = None
    countries: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    accounts: list[str] = field(default_factory=list)
    off_hours: bool | None = None
    date_from: str | None = None
    date_to: str | None = None
    label: str | None = None
    exceptions_only: bool = False
    top_n: int | None = None
    rank_by: str = "triage"
    limit: int | None = None
    notes: list[str] = field(default_factory=list)

    def has_filters(self) -> bool:
        return bool(self.tiers or self.rules or self.conditions or self.foreign is not None
                    or self.countries or self.channels or self.categories or self.accounts or self.off_hours
                    or self.date_from or self.date_to or self.label or self.exceptions_only)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["conditions"] = [list(c) for c in self.conditions]
        return d

    @classmethod
    def from_dict(cls, data: dict, pack: Pack = RETAIL) -> QuerySpec:
        """Build a spec from untrusted input (e.g. an LLM), rejecting anything off-schema."""
        if not isinstance(data, dict):
            raise ValueError("Query spec must be a JSON object.")
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown query field(s): {sorted(unknown)}")
        spec = cls()
        if "intent" in data:
            if data["intent"] not in {"filter", "top_accounts", "compare"}:
                raise ValueError(f"Invalid intent {data['intent']!r}")
            spec.intent = data["intent"]
        spec.tiers = [t.title() for t in data.get("tiers", []) if str(t).title() in TIERS]
        names = rule_names(pack)
        spec.rules = [r for r in data.get("rules", []) if r in names]
        for cond in data.get("conditions", []):
            if not isinstance(cond, (list, tuple)) or len(cond) != 3:
                raise ValueError(f"Invalid condition {cond!r}")
            fld, op, val = cond
            if fld not in NUMERIC_FIELDS or op not in OPS:
                raise ValueError(f"Invalid condition {cond!r}")
            spec.conditions.append((fld, op, float(val)))
        for key in ("foreign", "off_hours"):
            val = data.get(key)
            if val is not None and not isinstance(val, bool):
                raise ValueError(f"{key} must be true/false/null")
            setattr(spec, key, val)
        spec.countries = [c.upper() for c in data.get("countries", [])
                          if re.fullmatch(r"[A-Za-z]{2,3}", str(c))]
        spec.channels = [CHANNELS[c.lower()] for c in data.get("channels", [])
                         if str(c).lower() in CHANNELS]
        allowed = set(pack.categories.values())
        spec.categories = [str(c).upper() for c in data.get("categories", []) if str(c).upper() in allowed]
        spec.accounts = [pack.normalise_id(str(a)) for a in data.get("accounts", []) if SAFE_ID.match(str(a))]
        for key in ("date_from", "date_to"):
            val = data.get(key)
            if val is not None:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(val)):
                    raise ValueError(f"{key} must be YYYY-MM-DD")
                setattr(spec, key, str(val))
        label = data.get("label")
        if label is not None and label not in LABELS:
            raise ValueError(f"Invalid label {label!r}")
        spec.label = label
        spec.exceptions_only = bool(data.get("exceptions_only", False))
        if data.get("top_n") is not None:
            spec.top_n = max(1, min(int(data["top_n"]), MAX_TOP_N))
        if data.get("rank_by") is not None:
            if data["rank_by"] not in rank_metrics(pack):
                raise ValueError(f"Invalid rank_by {data['rank_by']!r}")
            spec.rank_by = data["rank_by"]
        if data.get("limit") is not None:
            spec.limit = max(1, min(int(data["limit"]), MAX_LIMIT))
        return spec


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
_NUM = r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m|thousand|million|mm)?\b"
_GT = r"(?:>=|>|=>|above|over|greater than|more than|exceeding|exceeds|at least|min(?:imum)?(?: of)?|from)"
_LT = r"(?:<=|<|=<|below|under|less than|at most|max(?:imum)?(?: of)?|up to|to)"
_OP_WORDS = {">": ">", ">=": ">=", "=>": ">=", "<": "<", "<=": "<=", "=<": "<=",
             "at least": ">=", "minimum": ">=", "minimum of": ">=", "min": ">=", "min of": ">=",
             "from": ">=", "at most": "<=", "maximum": "<=", "maximum of": "<=", "max": "<=",
             "max of": "<=", "up to": "<=", "to": "<="}


_WORD_NUMS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "twenty": 20, "fifty": 50, "a hundred": 100, "hundred": 100, "half a": 0.5,
              "a": 1}
_WORD_RE = re.compile(r"\b(" + "|".join(sorted(_WORD_NUMS, key=len, reverse=True)) + r")\s+(thousand|million)\b",
                      re.I)


def _words_to_digits(text: str) -> str:
    """'two million' -> '2 million', 'half a million' -> '0.5 million' (so amount parsing sees them)."""
    return _WORD_RE.sub(lambda m: f"{_WORD_NUMS[m.group(1).lower()]:g} {m.group(2)}", text)


def _num(value: str, unit: str | None) -> float:
    n = float(value.replace(",", ""))
    unit = (unit or "").lower()
    if unit in ("k", "thousand"):
        n *= 1_000
    elif unit in ("m", "mm", "million"):
        n *= 1_000_000
    return n


def _op(word: str) -> str:
    w = word.strip().lower()
    if w in _OP_WORDS:
        return _OP_WORDS[w]
    return ">" if re.match(_GT, w) else "<"


def _consume(pattern: str, text: str, flags: int = re.I) -> tuple[list[re.Match], str]:
    """Find all matches and blank them out so later patterns cannot re-read them."""
    matches = list(re.finditer(pattern, text, flags))
    for m in reversed(matches):
        text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    return matches, text


def parse_prompt(prompt: str, pack: Pack = RETAIL) -> QuerySpec:
    """Deterministically parse an analyst prompt into a `QuerySpec`."""
    spec = QuerySpec()
    text = " " + _words_to_digits((prompt or "").strip()) + " "
    if not text.strip():
        spec.notes.append("Empty question: here are the riskiest flagged payments.")
        spec.exceptions_only = True
        return spec
    low = text.lower()

    # --- intent: compare -----------------------------------------------------
    if re.search(r"\b(compare|comparison|versus|vs\.?|benchmark|which (?:approach|method) (?:works|is) best)\b",
                 low) or (
            re.search(r"\b(precision|recall|f1|accuracy|accurate|fraud caught)\b", low)
            and re.search(r"\b(rules?|ml|ai|model|isolation|triage|approach(?:es)?)\b", low)):
        spec.intent = "compare"

    # --- identifiers first (they contain digits) ------------------------------
    matches, text = _consume(rf"\b({pack.id_pattern})\b", text)
    spec.accounts += [pack.normalise_id(m.group(1)) for m in matches]
    matches, text = _consume(r"\baccount(?:_id)?\s*(?:id\s*)?[:#=]?\s*([A-Za-z0-9_.\-]*\d[A-Za-z0-9_.\-]*)\b", text)
    spec.accounts += [m.group(1) for m in matches if SAFE_ID.match(m.group(1))]

    # --- dates ----------------------------------------------------------------
    d = r"(\d{4}-\d{2}-\d{2})"
    matches, text = _consume(rf"\bbetween\s+{d}\s+and\s+{d}\b", text)
    for m in matches:
        spec.date_from, spec.date_to = sorted([m.group(1), m.group(2)])
    matches, text = _consume(rf"\b(on|after|since|from|before|until|to)\s+{d}\b", text)
    for m in matches:
        word, date = m.group(1).lower(), m.group(2)
        if word == "on":
            spec.date_from = spec.date_to = date
        elif word in ("after", "since", "from"):
            spec.date_from = date
        else:
            spec.date_to = date
    matches, text = _consume(rf"\b{d}\b", text)
    for m in matches:
        spec.date_from = spec.date_to = m.group(1)

    # --- top N ------------------------------------------------------------------
    matches, text = _consume(
        r"\b(?:top|worst|riskiest|highest[- ]risk)\s+(\d{1,4})?\s*(accounts?|customers?|clients?|recipients?|payees?|mules?|beneficiar(?:y|ies))"  # noqa: E501
        r"(?:\s+(?:by|with|ranked by|for)\s+(?:the\s+)?(?:most\s+)?([a-z\- ]+?))?(?=$|[,.;]|\s+(?:in|with|above|over|below|under|where|and|that)\b|\s*$)",  # noqa: E501
        text)
    for m in matches:
        spec.intent = "top_accounts"
        spec.top_n = max(1, min(int(m.group(1) or 10), MAX_TOP_N))
        spec.rank_by = _rank_metric(m.group(3) or "", pack)
    matches, text = _consume(
        r"\b(?:top|first|latest)\s+(\d{1,4})\s*(transactions?|txns?|cases?|exceptions?|alerts?|rows?)?", text)
    for m in matches:
        spec.limit = max(1, min(int(m.group(1)), MAX_LIMIT))
    if spec.intent == "filter" and re.search(r"\b(top|riskiest|worst)\s+(accounts?|customers?|recipients?)\b", low):
        spec.intent, spec.top_n = "top_accounts", spec.top_n or 10

    # --- numeric conditions: triage / ML score before plain amounts -------------
    for key, field_pat in (("triage", r"(?:triage(?:\s+score)?|risk\s+score|priority\s+score)"),
                           ("ml", r"(?:ml(?:\s+anomaly)?(?:\s+score)?|anomaly\s+score|model\s+score"
                                  r"|isolation\s+forest\s+score|ai(?:\s+fraud)?\s+score"
                                  r"|unusual(?:[- ]activity)?\s+score)")):
        matches, text = _consume(
            rf"\b{field_pat}\s*(?:is\s+)?(?:between\s+)(\d+(?:\.\d+)?)\s*(?:and|-|to)\s*(\d+(?:\.\d+)?)", text)
        for m in matches:
            lo, hi = sorted([float(m.group(1)), float(m.group(2))])
            spec.conditions += [(key, ">=", lo), (key, "<=", hi)]
        matches, text = _consume(rf"\b{field_pat}\s*(?:is\s+|of\s+)?({_GT}|{_LT})\s*(\d+(?:\.\d+)?)", text)
        for m in matches:
            spec.conditions.append((key, _op(m.group(1)), float(m.group(2))))
        matches, text = _consume(rf"({_GT}|{_LT})\s*(\d+(?:\.\d+)?)\s*{field_pat}", text)
        for m in matches:
            spec.conditions.append((key, _op(m.group(1)), float(m.group(2))))

    matches, text = _consume(rf"\bbetween\s+{_NUM}\s*(?:and|-|to)\s*{_NUM}", text)
    for m in matches:
        lo, hi = sorted([_num(m.group(1), m.group(2)), _num(m.group(3), m.group(4))])
        spec.conditions += [("amount", ">=", lo), ("amount", "<=", hi)]
    matches, text = _consume(rf"(?<![a-z])({_GT}|{_LT})\s*{_NUM}", text)
    for m in matches:
        spec.conditions.append(("amount", _op(m.group(1)), _num(m.group(2), m.group(3))))

    low = text.lower()

    # --- risk tiers ---------------------------------------------------------------
    if re.search(r"\bpriority\s+(queue|cases?)\b|\bhigh[- ]priority\b", low):
        spec.tiers += ["Critical", "High"]
        low = re.sub(r"\bhigh[- ]priority\b", " ", low)
    for tier in TIERS:
        if re.search(rf"\b{tier.lower()}(?:[- ]risk|[- ]tier)?\b", low):
            spec.tiers.append(tier)

    # --- controls -------------------------------------------------------------------
    rank_words = {c.key: c.pattern for c in pack.controls}
    if re.search(r"\b(ml[- ]only|model[- ]only|ai[- ]only|only (?:the )?ai|no rules?|missed by (?:the )?rules"
                 r"|ml escalat\w*)", low):
        spec.rules.append("ml_only")
    for key, pat in rank_words.items():
        if re.search(rf"\b(?:{pat})", low) and not (spec.intent == "top_accounts" and spec.rank_by == key):
            spec.rules.append(key)
    if re.search(r"\b(any rule|rule hits?|flagged by (?:the )?rules|rule[- ]flagged)\b", low):
        spec.rules.append("any_rule")

    # --- geography, channel, timing -----------------------------------------------------
    if re.search(r"\b(foreign|international|cross[- ]border|overseas|offshore|abroad)\b", low):
        spec.foreign = True
    elif re.search(r"\b(domestic|local|onshore)\b", low):
        spec.foreign = False
    for m in re.finditer(r"\b(?:in|from|country|countries|to|or|and|,)\s*([A-Z]{2})\b", text):
        code = m.group(1)
        if code not in {"OR", "IN", "ML", "VS", "TO", "AN", "BY", "ON"} and code not in spec.countries:
            spec.countries.append(code)
    for name, code in COUNTRY_NAMES.items():
        if re.search(rf"\b{name}\b", low) and code not in spec.countries:
            spec.countries.append(code)
    if pack.key == "retail":
        for word, chan in CHANNELS.items():
            if re.search(rf"\b{word}\b", low) and chan not in spec.channels:
                spec.channels.append(chan)
    for pat, cat in pack.categories.items():
        if re.search(rf"\b(?:{pat})\b", low) and cat not in spec.categories:
            spec.categories.append(cat)
    if re.search(r"\b(night|overnight|off[- ]hours?|after[- ]hours|late[- ]night|midnight|early morning)\b", low):
        spec.off_hours = True

    # --- ground-truth views ------------------------------------------------------------------
    if re.search(r"\bfalse[- ](?:positives?|alarms?)\b", low):
        spec.label = "false_positive"
    elif re.search(r"\b(missed|false[- ]negatives?|slipped through)\b", low):
        spec.label = "missed"
    elif re.search(r"\b(confirmed|true positives?|actual (?:fraud|anomal\w*)|real (?:fraud|anomal\w*))\b", low):
        spec.label = "confirmed"

    if re.search(r"\b(exceptions?|alerts?|flagged|queue|cases?)\b", low) and not spec.label:
        spec.exceptions_only = True

    # De-duplicate while preserving order.
    spec.tiers = list(dict.fromkeys(spec.tiers))
    spec.rules = list(dict.fromkeys(spec.rules))
    spec.accounts = list(dict.fromkeys(spec.accounts))
    spec.conditions = list(dict.fromkeys(spec.conditions))

    if spec.intent == "filter" and not spec.has_filters() and spec.limit is None:
        spec.notes.append(NO_MATCH_NOTE)
        spec.exceptions_only = True
    for fld, op, val in spec.conditions:
        if fld in ("triage", "ml") and (val > 100 or val < 0):
            name = {"triage": "Risk", "ml": "AI"}[fld]
            spec.notes.append(f"{name} scores go from 0 to 100 (bounded 0-100), so '{op} {val:g}' can't match.")
    return spec


def understood(spec: QuerySpec) -> bool:
    """False when the parser fell back to its default view (it recognised nothing)."""
    return NO_MATCH_NOTE not in spec.notes and not any(n.startswith("Empty question") for n in spec.notes)


def _rank_metric(clause: str, pack: Pack = RETAIL) -> str:
    c = clause.lower()
    controls = ((("velocity", r"velocit|rapid|burst|spike"), ("structuring", r"structur|smurf|split"),
                 ("amount_outlier", r"outlier")) if pack.key == "retail"
                else tuple((ctl.key, ctl.pattern) for ctl in pack.controls))
    for key, pat in (*controls, ("rule_hits", r"rule"),
                     ("priority", r"priority|critical"), ("exceptions", r"exception|alert|flag"),
                     ("amount", r"amount|value|volume|spend|dollar|money"), ("triage", r"triage|risk|score")):
        if re.search(pat, c):
            return key
    return "triage"


# --------------------------------------------------------------------------- #
# SQL generation
# --------------------------------------------------------------------------- #
def _sql_num(value: float) -> str:
    """Plain decimal literal (2000000, 9.5) - never scientific notation in audited SQL."""
    v = float(value)
    return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)


def _lit(value: str) -> str:
    if not SAFE_ID.match(value):
        raise ValueError(f"Unsafe identifier {value!r}")
    return "'" + value.replace("'", "''") + "'"


def _where(spec: QuerySpec, has_labels: bool, pack: Pack = RETAIL,
           columns: set[str] | None = None) -> list[str]:
    """WHERE terms for a spec. Filters on columns the dataset lacks are dropped (with a note)."""
    w: list[str] = []
    keys = rule_keys(pack)

    def available(col: str, what: str) -> bool:
        if columns is None or col in columns:
            return True
        note = f"The {what.lower()} part was skipped: this data has no `{col}` column."
        if note not in spec.notes:
            spec.notes.append(note)
        return False

    if spec.tiers:
        w.append("risk_tier IN (" + ", ".join(_lit(t) for t in spec.tiers) + ")")
    rule_terms = []
    for r in spec.rules:
        if r in keys:
            rule_terms.append(f"{keys[r]} = 1")
        elif r == "ml_only":
            gb = (columns is None and pack.key != "retail") or (columns is not None and "gb_flag" in columns)
            rule_terms.append("(rule_flag = 0 AND (ml_flag = 1 OR gb_flag = 1))" if gb
                              else "(rule_flag = 0 AND ml_flag = 1)")
        elif r == "any_rule":
            rule_terms.append("rule_flag = 1")
    if rule_terms:
        w.append("(" + " OR ".join(rule_terms) + ")" if len(rule_terms) > 1 else rule_terms[0])
    fields = numeric_fields(pack)
    for fld, op, val in spec.conditions:
        w.append(f"{fields[fld]} {op} {_sql_num(val)}")
    if spec.foreign is not None and available("is_foreign", "Abroad/home"):
        w.append(f"is_foreign = {int(spec.foreign)}")
    if spec.countries and available("country", "Country"):
        w.append("country IN (" + ", ".join(_lit(c) for c in spec.countries) + ")")
    if spec.channels and available("channel", "How paid"):
        w.append("channel IN (" + ", ".join(_lit(c) for c in spec.channels) + ")")
    if spec.categories and available("merchant_category", pack.category_label):
        w.append("merchant_category IN (" + ", ".join(_lit(c) for c in spec.categories) + ")")
    if spec.accounts:
        ids = ", ".join(_lit(a) for a in spec.accounts)
        cols = [c for c in pack.account_columns if columns is None or c in columns] or ["account_id"]
        terms = [f"{c} IN ({ids})" for c in cols]
        w.append(terms[0] if len(terms) == 1 else "(" + " OR ".join(terms) + ")")
    if spec.off_hours:
        w.append("hour(timestamp) < 6")
    if spec.date_from:
        w.append(f"CAST(timestamp AS DATE) >= DATE '{spec.date_from}'")
    if spec.date_to:
        w.append(f"CAST(timestamp AS DATE) <= DATE '{spec.date_to}'")
    if spec.label and has_labels:
        w.append({
            "confirmed": "ground_truth_anomaly = 1",
            "false_positive": "ground_truth_anomaly = 0 AND (rule_flag = 1 OR priority_flag = 1)",
            "missed": "ground_truth_anomaly = 1 AND priority_flag = 0",
        }[spec.label])
    if spec.exceptions_only:
        w.append("is_exception = 1")
    return w


def compare_approaches(pack: Pack = RETAIL, columns: set[str] | None = None) -> list[tuple[str, str]]:
    approaches = [("Existing bank flag", "incumbent_flag"), ("Fixed rules", "rule_flag"),
                  ("Unusual-activity detector", "ml_flag"), ("AI fraud model", "gb_flag"),
                  ("Combined score", "priority_flag")]
    if pack.key == "retail":
        approaches = [a for a in approaches if a[1] in ("rule_flag", "ml_flag", "priority_flag")]
    return [a for a in approaches if columns is None or a[1] in columns]


def to_sql(spec: QuerySpec, has_labels: bool = True, table: str = "scored", pack: Pack = RETAIL,
           columns: set[str] | None = None, max_rows: int | None = None) -> str:
    """Compile a spec to the exact DuckDB statement that will be executed."""
    where = _where(spec, has_labels, pack, columns)
    where_sql = ("\nWHERE " + "\n  AND ".join(where)) if where else ""

    if spec.intent == "compare":
        def block(name: str, flag: str) -> str:
            if not has_labels:
                return f"SELECT '{name}' AS approach, SUM({flag}) AS flagged FROM {table}{where_sql}"
            return (f"SELECT '{name}' AS approach,\n"
                    f"       SUM({flag}) AS flagged,\n"
                    f"       SUM({flag} * ground_truth_anomaly) AS true_positives,\n"
                    f"       ROUND(SUM({flag} * ground_truth_anomaly) / NULLIF(SUM({flag}), 0), 3) AS precision,\n"
                    f"       ROUND(SUM({flag} * ground_truth_anomaly)"
                    f" / NULLIF(SUM(ground_truth_anomaly), 0), 3) AS recall\n"
                    f"FROM {table}{where_sql}")
        return "\nUNION ALL\n".join(block(n, f) for n, f in compare_approaches(pack, columns))

    if spec.intent == "top_accounts":
        metric_sql, _ = rank_metrics(pack)[spec.rank_by]
        entity = pack.entity_column
        width = max(len(c.column) for c in pack.controls) + 6
        control_lines = "".join(f"       {('SUM(' + c.column + ')').ljust(width)} AS {c.alias},\n"
                                for c in pack.controls)
        return (
            f"SELECT {entity},\n"
            f"       {'COUNT(*)'.ljust(width)} AS transactions,\n"
            f"{control_lines}"
            f"       {'SUM(is_exception)'.ljust(width)} AS exceptions,\n"
            f"       {'SUM(priority_flag)'.ljust(width)} AS priority_cases,\n"
            f"       {'MAX(triage_score)'.ljust(width)} AS max_triage,\n"
            f"       {'ROUND(SUM(amount), 2)'.ljust(width)} AS total_amount\n"
            f"FROM {table}{where_sql}\n"
            f"GROUP BY {entity}\n"
            f"HAVING {metric_sql} > 0\n"
            f"ORDER BY {metric_sql} DESC, max_triage DESC, {entity}\n"
            f"LIMIT {int(spec.top_n or 10)}"
        )

    cap = spec.limit if spec.limit else max_rows
    limit = f"\nLIMIT {int(cap)}" if cap else ""
    return f"SELECT *\nFROM {table}{where_sql}\nORDER BY triage_score DESC, txn_id{limit}"


# --------------------------------------------------------------------------- #
# Execution and executive summary
# --------------------------------------------------------------------------- #
@dataclass
class QueryResult:
    spec: QuerySpec
    sql: str
    frame: pd.DataFrame
    kind: str
    summary: str
    matched_txn_ids: list[str] = field(default_factory=list)
    total_matches: int | None = None


Source = pd.DataFrame | str | Path


def _open(source: Source) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    if isinstance(source, pd.DataFrame):
        con.register("scored", source)
    else:
        path = Path(source).as_posix().replace("'", "''")
        con.execute(f"CREATE VIEW scored AS SELECT * FROM read_parquet('{path}')")
    return con


def run_query(source: Source, spec: QuerySpec | str, pack: Pack = RETAIL,
              max_rows: int | None = None) -> QueryResult:
    """Execute a prompt or spec with DuckDB against a scored DataFrame or Parquet file.

    `max_rows` caps the rows returned for a filter query (the summary still covers every match).
    """
    if isinstance(spec, str):
        spec = parse_prompt(spec, pack)
    with _open(source) as con:
        columns = {r[0] for r in con.execute("DESCRIBE scored").fetchall()}
        has_labels = "ground_truth_anomaly" in columns
        if spec.label and not has_labels:
            spec.notes.append("The real-fraud part was skipped: this data has no labels saying which payments "
                              "were really fraud.")
        sql = to_sql(spec, has_labels, pack=pack, columns=columns, max_rows=max_rows)
        frame = con.execute(sql).df()
        total = None
        if spec.intent == "compare":
            summary, ids = _summarise_compare(frame, has_labels), []
        elif spec.intent == "top_accounts":
            summary, ids = _summarise_accounts(con, frame, spec, pack), []
        else:
            stats = _filter_stats(con, spec, has_labels, pack, columns)
            total = stats["n"]
            summary = _summarise_filter(con, frame, spec, stats, has_labels, pack, columns)
            ids = frame["txn_id"].astype(str).tolist() if "txn_id" in frame else []
    if spec.notes:
        summary = summary + " " + " ".join(dict.fromkeys(spec.notes))
    return QueryResult(spec=spec, sql=sql, frame=frame, kind=spec.intent, summary=summary,
                       matched_txn_ids=ids, total_matches=total)


def _filter_stats(con, spec: QuerySpec, has_labels: bool, pack: Pack, columns: set[str]) -> dict:
    where = _where(spec, has_labels, pack, columns)
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    conf = "SUM(ground_truth_anomaly)" if has_labels else "NULL"
    n, amount, entities, priority, confirmed = con.execute(
        f"SELECT COUNT(*), COALESCE(SUM(amount), 0), COUNT(DISTINCT account_id), "
        f"SUM(CASE WHEN risk_tier IN ('Critical', 'High') THEN 1 ELSE 0 END), {conf} "
        f"FROM scored{where_sql}").fetchone()
    population = con.execute("SELECT COUNT(*) FROM scored").fetchone()[0]
    return {"n": int(n), "amount": float(amount), "entities": int(entities), "priority": int(priority or 0),
            "confirmed": None if confirmed is None else int(confirmed), "population": int(population)}


def _missing_accounts(con, spec: QuerySpec, pack: Pack, columns: set[str]) -> list[str]:
    if not spec.accounts:
        return []
    cols = [c for c in pack.account_columns if c in columns] or ["account_id"]
    ids = ", ".join(_lit(a) for a in spec.accounts)
    found: set[str] = set()
    for c in cols:
        found |= {str(r[0]) for r in con.execute(f"SELECT DISTINCT {c} FROM scored WHERE {c} IN ({ids})").fetchall()}
    return [a for a in spec.accounts if a not in found]


def _summarise_filter(con, frame: pd.DataFrame, spec: QuerySpec, stats: dict, has_labels: bool,
                      pack: Pack, columns: set[str]) -> str:
    n, total = stats["n"], stats["population"]
    if n == 0:
        msg = "No payments match."
        missing = _missing_accounts(con, spec, pack, columns)
        if missing:
            msg += f" Account(s) not found in this data: {', '.join(missing)}."
        else:
            msg += " " + (_relaxation_hint(con, spec, has_labels, pack, columns)
                          or "Try a lower number or fewer conditions.")
        return msg
    top = frame.iloc[0]
    parts = [
        f"{n:,} payments match ({n / max(total, 1):.2%} of all payments), worth "
        f"${stats['amount']:,.0f} in total, from {stats['entities']:,} accounts.",
        f"{stats['priority']:,} of them ({stats['priority'] / n:.0%}) are Critical or High risk.",
    ]
    if stats["confirmed"] is not None:
        conf = stats["confirmed"]
        parts.append(f"{conf:,} ({conf / n:.0%}) were really fraud.")
    parts.append(f"Riskiest: payment {top['txn_id']} from {top['account_id']} "
                 f"(${top['amount']:,.2f}, risk score {top['triage_score']:.0f}, {top['risk_tier']}).")
    if spec.limit and len(frame) == spec.limit:
        parts.append(f"Showing the {spec.limit:,} riskiest.")
    elif len(frame) < n:
        parts.append(f"Showing the {len(frame):,} riskiest.")
    return " ".join(parts)


def _relaxation_hint(con, spec: QuerySpec, has_labels: bool, pack: Pack, columns: set[str]) -> str | None:
    """For an empty result, report the closest achievable value of each numeric filter."""
    names = {"amount": "amount", "triage": "risk score", "ml": "AI score"}
    fields = numeric_fields(pack)
    for i, (fld, op, val) in enumerate(spec.conditions):
        relaxed = QuerySpec(**{**spec.__dict__, "conditions": spec.conditions[:i] + spec.conditions[i + 1:],
                               "notes": [], "limit": None})
        where = _where(relaxed, has_labels, pack, columns)
        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        agg = "MAX" if op in (">", ">=") else "MIN"
        count, best = con.execute(f"SELECT COUNT(*), {agg}({fields[fld]}) FROM scored{where_sql}").fetchone()
        if not count:
            continue
        shown = f"${best:,.2f}" if fld == "amount" else f"{best:.0f}"
        bound = "highest" if op in (">", ">=") else "lowest"
        return (f"Without the '{names[fld]} {op} {val:g}' condition, {count:,} payments match "
                f"and the {bound} {names[fld]} among them is {shown}.")
    return None


def _summarise_accounts(con, frame: pd.DataFrame, spec: QuerySpec, pack: Pack) -> str:
    _, label = rank_metrics(pack)[spec.rank_by]
    noun = "recipient" if pack.entity_column == "counterparty_id" else "account"
    if frame.empty:
        columns = {r[0] for r in con.execute("DESCRIBE scored").fetchall()}
        missing = _missing_accounts(con, spec, pack, columns)
        extra = f" Account(s) not found: {', '.join(missing)}." if missing else ""
        return f"No {noun}s have any {label} with these conditions.{extra}"
    lead = frame.iloc[0]
    metric_col = {**{c.key: c.alias for c in pack.controls}, "exceptions": "exceptions",
                  "priority": "priority_cases", "triage": "max_triage",
                  "amount": "total_amount"}.get(spec.rank_by)
    lead_val = f" ({lead[metric_col]:,.0f} {label})" if metric_col else ""
    return (f"Top {len(frame):,} {noun}(s) by {label}. {lead[pack.entity_column]} is first{lead_val} "
            f"with {int(lead['priority_cases']):,} Critical/High cases and a highest risk score of "
            f"{lead['max_triage']:.0f}. Together these {noun}s have "
            f"{int(frame['priority_cases'].sum()):,} Critical/High cases.")


def _summarise_compare(frame: pd.DataFrame, has_labels: bool) -> str:
    rows = {r["approach"]: r for _, r in frame.iterrows()}
    order = [a for a in ("Fixed rules", "Unusual-activity detector", "AI fraud model", "Combined score")
             if a in rows]
    short = {"Fixed rules": "fixed rules", "Unusual-activity detector": "unusual-activity detector",
             "AI fraud model": "AI fraud model", "Combined score": "combined score"}
    tri, rules = rows.get("Combined score"), rows.get("Fixed rules")
    if not has_labels:
        sizes = ", ".join(f"{short[a]} {int(rows[a]['flagged'] or 0):,}" for a in order)
        return f"This data doesn't say which payments were really fraud, so only alert counts compare: {sizes}."

    def f(v):
        return "n/a" if pd.isna(v) else f"{v:.0%}"

    recall = ", ".join(f"{short[a]} {f(rows[a]['recall'])}" for a in order)
    precision = ", ".join(f"{short[a]} {f(rows[a]['precision'])}" for a in order)
    tail = ""
    if tri is not None and rules is not None:
        tail = (f" The combined score sends {int(tri['flagged'] or 0):,} cases for review, against "
                f"{int(rules['flagged'] or 0):,} alerts from the rules alone.")
    return f"Share of fraud caught - {recall}. Share of alerts that were really fraud - {precision}.{tail}"


def describe_spec(spec: QuerySpec, pack: Pack = RETAIL) -> list[str]:
    """Human-readable filter chips for the UI."""
    chips = []
    names = rule_names(pack)
    if spec.intent == "compare":
        chips.append("Comparing approaches")
    if spec.intent == "top_accounts":
        noun = "recipients" if pack.entity_column == "counterparty_id" else "accounts"
        chips.append(f"Top {spec.top_n} {noun} by {rank_metrics(pack)[spec.rank_by][1]}")
    chips += [f"Risk level: {t}" for t in spec.tiers]
    chips += [f"Rule: {names[r]}" for r in spec.rules]
    labels = {"amount": "Amount", "triage": "Risk score", "ml": "AI score"}
    for fld, op, val in spec.conditions:
        shown = f"${val:,.0f}" if fld == "amount" else f"{val:g}"
        chips.append(f"{labels[fld]} {op} {shown}")
    if spec.foreign is not None:
        chips.append("Paid abroad only" if spec.foreign else "Home country only")
    chips += [f"Country: {c}" for c in spec.countries]
    chips += [f"How paid: {c}" for c in spec.channels]
    chips += [f"{pack.category_label}: {c}" for c in spec.categories]
    chips += [f"Account: {a}" for a in spec.accounts]
    if spec.off_hours:
        chips.append("At night (midnight to 6am)")
    if spec.date_from or spec.date_to:
        chips.append(f"Dates: {spec.date_from or '...'} to {spec.date_to or '...'}")
    if spec.label:
        chips.append({"confirmed": "Real fraud", "false_positive": "False alarms",
                      "missed": "Fraud that was missed"}[spec.label])
    if spec.exceptions_only:
        chips.append("Flagged payments only")
    if spec.limit:
        chips.append(f"At most {spec.limit}")
    return chips
