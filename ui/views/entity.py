"""Entity 360: one account (retail) or recipient (mobile money) - history, timeline, signals, narrative."""

from __future__ import annotations

import duckdb
import pandas as pd
import streamlit as st

from ui import charts
from ui import components as C
from ui.context import Ctx, guarded
from ui.views.queue import narrative_panel

PLOT = {"displaylogo": False}


@st.cache_data(show_spinner="Loading the full history from the ledger...", max_entries=64)
def _history(path: str, column: str, entity: str, mtime: float) -> pd.DataFrame:
    """Every transaction for one entity, read from the full gold Parquet (not the working set)."""
    if column not in ("account_id", "counterparty_id"):
        raise ValueError("Unsupported entity column")
    with duckdb.connect() as con:
        df = con.execute(f"SELECT * FROM read_parquet(?) WHERE {column} = ? ORDER BY timestamp",
                         [path, entity]).df()
    df["risk_tier"] = df["risk_tier"].astype(str)
    df["rules_triggered"] = df["rules_triggered"].fillna("").astype(str)
    return df


def _entity_options(ctx: Ctx) -> list[str]:
    ent = ctx.pack.entity_column
    exc = ctx.frame[ctx.frame["is_exception"] == 1]
    ranked = exc.groupby(ent)["triage_score"].max().sort_values(ascending=False)
    return list(dict.fromkeys(list(ranked.index[:3000]) + (sorted(ctx.frame[ent].unique())[:2000]
                                                           if not ctx.is_large else [])))


@guarded("Entity 360")
def render(ctx: Ctx) -> None:
    pack, P, ent = ctx.pack, ctx.P, ctx.pack.entity_column
    noun = pack.entity_label
    st.markdown(C.page_hero(f"{noun} 360",
                            f"Everything about one {noun.lower()}: full transaction history from the ledger, "
                            "behavioural signals, the transaction under review and a drafted case narrative.",
                            kicker="Entity investigation"), unsafe_allow_html=True)
    options = _entity_options(ctx)
    default = st.session_state.get("deep_entity")
    if default is not None and default not in options:
        options = [default, *options]
    if not options:
        st.markdown(C.empty_state(f"No {noun.lower()}s available."), unsafe_allow_html=True)
        return
    entity = st.selectbox(noun, options, index=options.index(default) if default in options else 0,
                          key="deep_select", help="Pre-filled from your selection; ranked by peak triage.")
    st.session_state["deep_entity"] = entity
    if ctx.is_large:
        hist = _history(ctx.source.as_posix(), ent, str(entity), ctx.source.stat().st_mtime)
    else:
        hist = ctx.frame[ctx.frame[ent] == entity].sort_values("timestamp")
    if hist.empty:
        st.markdown(C.empty_state(f"No transactions found for {entity}."), unsafe_allow_html=True)
        return

    exc = hist[hist["is_exception"] == 1]
    if pack.key == "mobile_money":
        last = C.Kpi("Distinct payers", f"{hist['account_id'].nunique():,}",
                     f"{(hist['merchant_category'].isin(['TRANSFER', 'CASH_OUT'])).mean():.0%} transfers / cash-outs",
                     accent=P.neutral)
    else:
        last = C.Kpi("Foreign share", f"{hist['is_foreign'].mean():.0%}",
                     f"{hist['country'].nunique()} countries · {hist['channel'].nunique()} channels", accent=P.neutral)
    cards = [
        C.Kpi("Transactions", f"{len(hist):,}", f"{hist['timestamp'].min():%b %d} → {hist['timestamp'].max():%b %d}",
              accent=P.accent),
        C.Kpi("Exceptions", f"{len(exc):,}", f"{len(exc) / max(len(hist), 1):.0%} of activity",
              accent=P.tiers["Medium"]),
        C.Kpi("Priority cases", f"{int(hist['priority_flag'].sum()):,}", "Critical + High", accent=P.tiers["Critical"]),
        C.Kpi("Peak triage", f"{hist['triage_score'].max():.0f}", "of 100", accent=P.tiers["High"]),
        C.Kpi("Total volume", f"${hist['amount'].sum():,.0f}", f"median ${hist['amount'].median():,.0f}",
              accent=P.tiers["Low"]),
        last,
    ]
    st.markdown(C.kpi_bento(cards), unsafe_allow_html=True)

    txn_options = (exc if not exc.empty else hist).sort_values("triage_score", ascending=False)["txn_id"].tolist()
    chosen = st.session_state.get("deep_txn")
    if chosen not in txn_options:
        chosen = txn_options[0]
    left, right = st.columns([3, 2], gap="medium")
    with right, st.container(border=True):
        st.markdown(C.panel_title("Transaction under review"), unsafe_allow_html=True)

        def _label(t: str) -> str:
            r = hist[hist["txn_id"] == t].iloc[0]
            return f"{t} · {r['risk_tier']} {r['triage_score']:.0f} · ${r['amount']:,.2f}"

        txn_id = st.selectbox("Transaction", txn_options, index=txn_options.index(chosen), key="deep_txn_select",
                              format_func=_label)
        st.session_state["deep_txn"] = txn_id
        row = hist[hist["txn_id"] == txn_id].iloc[0]
        st.markdown(f"{C.tier_badge(row['risk_tier'])} &nbsp; triage **{row['triage_score']:.0f}** · "
                    f"{pack.score_label.lower()} **{row[pack.score_column]:.0f}** · rule severity "
                    f"**{row['rule_severity']:.0f}**", unsafe_allow_html=True)
        st.markdown(C.chips([r.strip() for r in str(row["rules_triggered"]).split(";") if r.strip()]
                            or ["No static control fired"]), unsafe_allow_html=True)
        st.markdown(C.reason_box(row["audit_reason"] or "Within expected behaviour - no exception raised."),
                    unsafe_allow_html=True)
        narrative_panel(ctx, row.to_dict(), "entity")
    with left, st.container(border=True):
        st.markdown(C.panel_title("Transaction timeline", "Marker size = triage score · shape + colour = tier"),
                    unsafe_allow_html=True)
        st.plotly_chart(charts.account_timeline(hist, P, txn_id, ctx.context_cols), config=PLOT)

    with st.container(border=True):
        normal = ctx.frame[ctx.frame["is_exception"] == 0] if ctx.is_large else ctx.frame
        st.markdown(C.panel_title("Behavioural signal profile",
                                  "Percentile of each signal for this transaction vs "
                                  + ("normal (non-exception) transactions" if ctx.is_large else "all transactions")
                                  + " · a profile, not an additive attribution"), unsafe_allow_html=True)
        signals = charts.feature_signals(row, normal, pack.signals)
        if signals.empty:
            st.caption("No behavioural signals are available for this dataset.")
        else:
            axis = "Percentile vs normal transactions" if ctx.is_large else "Percentile vs all transactions"
            st.plotly_chart(charts.feature_signal_bar(signals, P, axis), config=PLOT)

    with st.expander(f"All {len(hist):,} transactions for {entity}", icon=":material/table:"):
        cols = [c for c in ("txn_id", "timestamp", "account_id", "counterparty_id", "amount", "merchant_category",
                            "channel", "country", "risk_tier", "triage_score", "rules_triggered") if c in hist.columns]
        st.dataframe(hist[cols].sort_values("timestamp", ascending=False), hide_index=True, column_config={
            "amount": st.column_config.NumberColumn(format="dollar"),
            "triage_score": st.column_config.ProgressColumn("Triage", min_value=0, max_value=100, format="%.0f")})
