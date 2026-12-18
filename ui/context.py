"""
Shared console context: dataset selection and loading, sidebar filters, header and
error guard. Built once per script run by `app.py` and handed to every page.

Large ledgers (the 6.36M-row PaySim run) are never loaded whole: pages get a
working set (`frame`: every Critical/High case, a capped Medium tier, sampled
exceptions and background rows, and every confirmed fraud), headline numbers come
from metrics.json computed on the full population, and investigations query the
full gold Parquet through DuckDB.
"""

from __future__ import annotations

import functools
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from src import registry
from src.packs import Pack
from ui import components as C
from ui import state, theme
from ui.filters import ML_ONLY, Filters, apply_filters, rule_filters

log = logging.getLogger("control_console")

PERSIST_KEYS = ["dataset_id", "selected_txns", "deep_entity", "deep_txn", "pulse_freq", "scenarios",
                "inv_prompt", "chat_history"]
SESSION_RESET_ON_SWITCH = ["selected_txns", "_last_pick", "deep_entity", "deep_txn", "inv_prompt", "inv_chip"]


@dataclass
class Ctx:
    ds: registry.Dataset
    pack: Pack
    metrics: dict
    frame: pd.DataFrame
    quality: dict | None
    manifest: dict | None
    hourly: pd.DataFrame | None
    P: theme.Palette
    mode: str
    filters: Filters
    view: pd.DataFrame

    @property
    def source(self) -> Path:
        return self.ds.scored_path

    @property
    def is_large(self) -> bool:
        return self.ds.is_large

    @property
    def has_labels(self) -> bool:
        return bool(self.metrics.get("has_labels", "ground_truth_anomaly" in self.frame.columns))

    @property
    def comp(self) -> dict:
        return {r["approach"]: r for r in self.metrics["comparison"]}

    @property
    def queue(self) -> dict:
        return self.metrics["queue"]

    @property
    def key(self) -> str:
        """Cache key that changes whenever the dataset is re-scored."""
        return f"{self.ds.id}|{self.metrics.get('generated_at')}|{len(self.frame)}"

    @property
    def score_col(self) -> str:
        return self.pack.score_column

    @property
    def scatter_y(self) -> tuple[str, str]:
        """Continuous model score for scatter plots (the full fraud model is near-binary on PaySim)."""
        if self.pack.key == "mobile_money" and "ml_behaviour_score" in self.frame.columns:
            return "ml_behaviour_score", "AI score without balances (0-100)"
        return "ml_anomaly_score", "Unusual-activity score (0-100)"

    @property
    def context_cols(self) -> tuple[str, str]:
        return ("merchant_category", "counterparty_id") if self.pack.key == "mobile_money" else ("channel", "country")


def guarded(name: str):
    """Decorator: render a section, converting any exception into a friendly message."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception:  # never leak a traceback to the viewer
                log.exception("Section %s failed", name)
                st.error(f"The **{name}** section couldn't be shown with this data or these choices. "
                         "Try changing the choices, or prepare the data again.", icon=":material/error:")
        return inner
    return wrap


# --------------------------------------------------------------------------- #
# Loading (cached on file modification times)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading scored transactions...", max_entries=6)
def _load_frame(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["risk_tier"] = df["risk_tier"].astype(str)
    for col in ("rules_triggered", "audit_reason"):
        if col in df:
            df[col] = df[col].fillna("").astype(str)
    return df


@st.cache_data(show_spinner=False, max_entries=12)
def _load_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=6)
def _load_hourly(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def _mtime(p: Path | None) -> float:
    return p.stat().st_mtime if p is not None and p.exists() else 0.0


def load_metrics(ds: registry.Dataset) -> dict:
    return _load_json(str(ds.metrics_path), _mtime(ds.metrics_path))


def _optional_json(ds: registry.Dataset, name: str) -> dict | None:
    p = ds.optional(name)
    return _load_json(str(p), _mtime(p)) if p else None


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def _on_dataset_change() -> None:
    for k in SESSION_RESET_ON_SWITCH:
        st.session_state.pop(k, None)


def _dataset_label(d: registry.Dataset) -> str:
    kind = {"demo": "Sample", "paysim": "PaySim", "upload": "Your upload"}.get(d.kind, d.kind)
    return f"{d.name} · {d.rows:,} payments · {kind}"


def _sidebar_dataset(datasets: list[registry.Dataset]) -> registry.Dataset:
    ids = [d.id for d in datasets]
    current = st.session_state.get("dataset_id")
    if current not in ids:
        st.session_state["dataset_id"] = "paysim" if "paysim" in ids else ids[0]
    by_id = {d.id: d for d in datasets}
    st.selectbox("Data to look at", ids, key="dataset_id", format_func=lambda i: _dataset_label(by_id[i]),
                 on_change=_on_dataset_change,
                 help="Pick which set of payments to explore: the sample bank data, PaySim, or files you uploaded.")
    return by_id[st.session_state["dataset_id"]]


def _sidebar_filters(ds: registry.Dataset, pack: Pack, has_foreign: bool) -> Filters:
    sfx = ds.id
    st.markdown("##### Narrow down")
    tiers = st.multiselect("Risk level", theme.TIER_ORDER, default=["Critical", "High", "Medium"],
                           key=f"f_tiers_{sfx}")
    rules_sel = st.multiselect("Rule broken", [*rule_filters(pack), ML_ONLY], key=f"f_rules_{sfx}",
                               help="Leave empty to see everything flagged. Picking several shows payments that "
                                    "broke any of them.")
    min_score = st.slider("Lowest risk score to show", 0, 100, 0, step=5, key=f"f_min_{sfx}",
                          help="Every payment gets a risk score from 0 (safe) to 100 (almost certainly fraud).")
    foreign_only = st.toggle("Payments abroad only", key=f"f_foreign_{sfx}") if has_foreign else False
    placeholder = "e.g. ACC00563" if pack.key == "retail" else "e.g. C1231006815"
    account_q = st.text_input(f"Find an {'account' if pack.key == 'retail' else 'account (sender or receiver)'}",
                              placeholder=placeholder, key=f"f_acct_{sfx}")

    def _reset() -> None:
        for k in ("f_tiers", "f_rules", "f_min", "f_foreign", "f_acct"):
            st.session_state.pop(f"{k}_{sfx}", None)
        st.session_state.pop("selected_txns", None)

    st.button("Clear all", icon=":material/restart_alt:", on_click=_reset, width="stretch")
    return Filters(tiers=tiers, rules=rules_sel, min_score=float(min_score), foreign_only=foreign_only,
                   account_query=account_q)


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def no_data_screen(P: theme.Palette) -> None:
    st.markdown(C.page_hero("Fraud Check", "There is no data to show yet", ":material/database:"),
                unsafe_allow_html=True)
    st.markdown(C.empty_state("Prepare the sample data or the PaySim data, then reload this page."),
                unsafe_allow_html=True)
    st.code("python run_app.py                 # prepares the sample data and opens the app\n"
            "python -m src.paysim              # prepares PaySim (put the Kaggle file in dataset/)", language="bash")


def build(mode: str, P: theme.Palette, page_slugs: list[str]) -> Ctx | None:
    """Sidebar + data for this run. Returns None (after rendering a setup screen) when no data exists."""
    datasets = registry.discover()
    with st.sidebar:
        st.markdown(C.sidebar_brand(), unsafe_allow_html=True)
        if not datasets:
            return None
        ds = _sidebar_dataset(datasets)
        dark = st.toggle("Dark mode", value=(mode == "dark"), help="Switch between dark and light colours.")
        if dark != (mode == "dark"):
            st.session_state["theme_target"] = "dark" if dark else "light"
            state.persist_session(PERSIST_KEYS)
            st.rerun()

    metrics = load_metrics(ds)
    frame = _load_frame(str(ds.app_frame_path), _mtime(ds.app_frame_path))
    hourly_p = ds.optional("hourly.parquet")
    hourly = _load_hourly(str(hourly_p), _mtime(hourly_p)) if hourly_p else None
    pack = ds.pack
    with st.sidebar:
        filters = _sidebar_filters(ds, pack, "is_foreign" in frame.columns)
        st.divider()
        d = metrics.get("dataset", {})
        scope = (f"To stay fast, lists and charts show {len(frame):,} of the {d.get('transactions', 0):,} "
                 "payments (every high-risk one plus a sample). Headline numbers always use all of them.") \
            if ds.is_large else ""
        st.caption(f"**{ds.name}** · {pack.name}  \n{d.get('transactions', 0):,} payments · "
                   f"{d.get('start', '?')} → {d.get('end', '?')}  \nChecked {metrics.get('generated_at', 'n/a')}"
                   + (f"  \n{scope}" if scope else ""))
    view = apply_filters(frame, filters, pack)
    return Ctx(ds=ds, pack=pack, metrics=metrics, frame=frame, quality=_optional_json(ds, "quality.json"),
               manifest=_optional_json(ds, "manifest.json"), hourly=hourly, P=P, mode=mode, filters=filters,
               view=view)


def header(ctx: Ctx, copilot: str | None) -> None:
    d = ctx.metrics.get("dataset", {})
    q = ctx.quality.get("summary", {}) if ctx.quality else {}
    pills = [("Data checks passed" if (ctx.quality or {}).get("passed", True) else "Data checks failed",
              "live" if (ctx.quality or {}).get("passed", True) else "bad"),
             (ctx.ds.name, "accent"), (f"{d.get('transactions', 0):,} payments", ""),
             (f"{d.get('start', '?')} → {d.get('end', '?')}", ""),
             ("Known fraud marked" if ctx.has_labels else "No known fraud marked", "")]
    if q.get("warn"):
        pills.append((f"{q['warn']} data warning{'s' if q['warn'] > 1 else ''}", "warn"))
    if copilot:
        pills.append((copilot, "ai"))
    with st.container(key="app_header"):
        st.markdown(C.header("Fraud Check",
                             f"{ctx.pack.name} · spots risky payments using simple rules and AI", pills),
                    unsafe_allow_html=True)


def selected_ids() -> set[str]:
    return set(st.session_state.get("selected_txns") or [])
