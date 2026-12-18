"""Investigate: plain-English questions -> validated spec -> audited DuckDB SQL over the full ledger."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import llm
from src import query_engine as Q
from ui import charts, theme
from ui import components as C
from ui.context import Ctx, guarded

PLOT = {"displaylogo": False}
MAX_ROWS = 5_000


@st.cache_data(show_spinner=False, max_entries=256)
def _interpret(prompt: str, use_llm: bool, pack_key: str) -> llm.Interpretation:
    from src.packs import get_pack
    return llm.interpret(prompt, use_llm=use_llm, pack=get_pack(pack_key))


def _use_example() -> None:
    chip = st.session_state.get("inv_chip")
    if chip:
        st.session_state["inv_prompt"] = chip


def queue_columns(ctx: Ctx) -> list[str]:
    if ctx.pack.key == "mobile_money":
        return ["txn_id", "risk_tier", "triage_score", "account_id", "counterparty_id", "amount", "merchant_category",
                "rules_triggered", "audit_reason", "ml_fraud_score", "ml_behaviour_score", "timestamp"]
    return ["txn_id", "risk_tier", "triage_score", "account_id", "amount", "rules_triggered", "audit_reason",
            "ml_anomaly_score", "timestamp", "merchant_category", "channel", "country"]


def column_config(ctx: Ctx) -> dict:
    return {
        "txn_id": "Txn ID", "risk_tier": st.column_config.TextColumn("Tier", width="small"),
        "triage_score": st.column_config.ProgressColumn("Triage", min_value=0, max_value=100, format="%.0f"),
        "account_id": "Account" if ctx.pack.key == "retail" else "Payer", "counterparty_id": "Recipient",
        "amount": st.column_config.NumberColumn("Amount", format="dollar"),
        "rules_triggered": "Controls", "audit_reason": st.column_config.TextColumn("Audit rationale", width="large"),
        "ml_anomaly_score": st.column_config.NumberColumn("IForest", format="%.0f"),
        "ml_fraud_score": st.column_config.NumberColumn("Fraud model", format="%.0f"),
        "ml_behaviour_score": st.column_config.NumberColumn("Behaviour", format="%.0f"),
        "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
        "merchant_category": ctx.pack.category_label, "channel": "Channel", "country": "Country",
        "ground_truth_anomaly": st.column_config.CheckboxColumn("Ground truth"), "anomaly_type": "Type",
    }


def _human(col: str) -> str:
    return col.replace("_", " ").capitalize()


def _tier_style(P):
    def style(tier: str) -> str:
        t = str(tier).split(" ")[-1]
        return f"color: {P.tiers[t]}; font-weight: 650" if t in P.tiers else ""
    return style


def _filter_result(ctx: Ctx, result: Q.QueryResult) -> None:
    frame, P, ent = result.frame, ctx.P, ctx.pack.entity_column
    ids = set(result.matched_txn_ids)
    left, right = st.columns([7, 3], gap="medium")
    y_col, y_label = ctx.scatter_y
    with left, st.container(border=True):
        st.markdown(C.panel_title("Matches in context", "Matching transactions highlighted against the exception set"),
                    unsafe_allow_html=True)
        context = pd.concat([ctx.frame[ctx.frame["is_exception"] == 1], frame]).drop_duplicates("txn_id")
        context["risk_tier"] = context["risk_tier"].astype(str)
        st.plotly_chart(charts.scatter_amount_vs_ml(context, P, highlight=ids, y_col=y_col, y_label=y_label),
                        key="inv_scatter", config=PLOT)
    with right, st.container(border=True):
        st.markdown(C.panel_title("Result profile", f"{result.total_matches or len(frame):,} matches in the ledger"),
                    unsafe_allow_html=True)
        counts = frame["risk_tier"].astype(str).value_counts().reindex(theme.TIER_ORDER, fill_value=0)
        st.markdown(C.tier_counts(counts.to_dict()), unsafe_allow_html=True)
        st.markdown(C.stat_rows([("Exposure (shown rows)", f"${frame['amount'].sum():,.0f}"),
                                 (f"{ctx.pack.entity_label}s", f"{frame[ent].nunique():,}"),
                                 ("Mean triage", f"{frame['triage_score'].mean():.0f}")]), unsafe_allow_html=True)
        if st.button(f"Send {len(ids):,} matches to the queue", icon=":material/playlist_add_check:", width="stretch",
                     type="primary"):
            st.session_state["selected_txns"] = list(result.matched_txn_ids)
            st.session_state["_last_pick"] = None
            st.toast("Matches selected - open the Case Queue.", icon=":material/check:")
        top = frame.iloc[0]
        if st.button(f"Open {top[ent]} in Entity 360", icon=":material/person_search:", width="stretch"):
            st.session_state["deep_entity"], st.session_state["deep_txn"] = top[ent], top["txn_id"]
            st.switch_page(st.session_state["_pages"]["entity"])

    cols = [c for c in queue_columns(ctx) if c in frame.columns]
    shown = frame[cols].head(1000).copy()
    shown["risk_tier"] = shown["risk_tier"].astype(str).map(lambda t: f"{theme.TIER_GLYPHS.get(t, '')} {t}")
    st.dataframe(shown.style.map(_tier_style(P), subset=["risk_tier"]), hide_index=True, height=420,
                 column_config=column_config(ctx))
    if (result.total_matches or 0) > len(shown):
        st.caption(f"Showing the top {len(shown):,} of {result.total_matches:,} matches by triage score.")
    st.download_button("Download matches (CSV)", frame.to_csv(index=False).encode("utf-8"),
                       file_name="investigation_matches.csv", mime="text/csv", icon=":material/download:")


def _accounts_result(ctx: Ctx, result: Q.QueryResult) -> None:
    frame, ent = result.frame, ctx.pack.entity_column
    col = {**{c.key: c.alias for c in ctx.pack.controls}, "exceptions": "exceptions", "priority": "priority_cases",
           "triage": "max_triage", "amount": "total_amount", "rule_hits": "exceptions"}.get(result.spec.rank_by,
                                                                                            "exceptions")
    label = Q.rank_metrics(ctx.pack)[result.spec.rank_by][1]
    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(border=True):
        st.markdown(C.panel_title(f"Top {ctx.pack.entity_label.lower()}s by {label}"), unsafe_allow_html=True)
        st.plotly_chart(charts.top_accounts_bar(frame, col, label.capitalize(), ctx.P, entity_col=ent), config=PLOT)
    with right, st.container(border=True):
        st.markdown(C.panel_title(f"{ctx.pack.entity_label}s", "Open one in Entity 360"), unsafe_allow_html=True)
        aliases = {c.alias: c.label for c in ctx.pack.controls}
        cfg = {c: aliases.get(c, _human(c)) for c in frame.columns}
        cfg.update({ent: ctx.pack.entity_label, "priority_cases": "Critical/High",
                    "max_triage": st.column_config.ProgressColumn("Peak triage", min_value=0, max_value=100,
                                                                  format="%.0f"),
                    "total_amount": st.column_config.NumberColumn("Volume", format="dollar")})
        st.dataframe(frame, hide_index=True, height=360, column_config=cfg)
        pick = st.selectbox(ctx.pack.entity_label, frame[ent].tolist(), key="inv_acct_pick")
        if st.button("Open in Entity 360", icon=":material/person_search:", width="stretch"):
            st.session_state["deep_entity"] = pick
            st.session_state.pop("deep_txn", None)
            st.switch_page(st.session_state["_pages"]["entity"])


def _compare_result(ctx: Ctx, result: Q.QueryResult) -> None:
    frame = result.frame.copy()
    if "precision" in frame and "recall" in frame:
        pr = frame["precision"].astype(float), frame["recall"].astype(float)
        frame["f1"] = (2 * pr[0] * pr[1] / (pr[0] + pr[1])).where((pr[0] + pr[1]) > 0)
    else:
        frame["precision"] = frame["recall"] = frame["f1"] = None
    with st.container(border=True):
        st.markdown(C.panel_title("Approach comparison", "Recomputed live over the prompt's scope"),
                    unsafe_allow_html=True)
        records = frame.astype(object).where(frame.notna(), None).to_dict("records")
        st.plotly_chart(charts.benchmark_chart({"comparison": records}, ctx.P), key="inv_bench", config=PLOT)
        cfg = {c: _human(c) for c in frame.columns}
        cfg.update({c: st.column_config.NumberColumn(c.capitalize() if c != "f1" else "F1", format="%.3f")
                    for c in ("precision", "recall", "f1")})
        st.dataframe(frame, hide_index=True, column_config=cfg)


@guarded("Investigate")
def render(ctx: Ctx) -> None:
    st.markdown(C.page_hero("Ask the ledger",
                            "Plain-English questions compile to a validated query spec and the exact DuckDB SQL that "
                            f"ran over all {ctx.metrics.get('dataset', {}).get('transactions', 0):,} transactions. "
                            "The prompt is never executed as SQL.", kicker="Investigate"), unsafe_allow_html=True)
    status = llm.status()
    with st.form("inv_form", border=False):
        c1, c2, c3 = st.columns([6, 1.6, 1], vertical_alignment="bottom")
        c1.text_input("Investigation prompt", key="inv_prompt", max_chars=llm.MAX_PROMPT_CHARS,
                      placeholder=f"e.g. {Q.example_prompts(ctx.pack)[0]}", label_visibility="collapsed")
        use_ai = c2.toggle("Local AI assist", value=status.available, disabled=not status.available, key="inv_ai",
                           help=("The deterministic parser answers every prompt it understands instantly; "
                                 f"{status.model or 'the local model'} handles the rest. " if status.available
                                 else status.detail))
        c3.form_submit_button("Run", icon=":material/search:", type="primary", width="stretch")
    st.pills("Examples", Q.example_prompts(ctx.pack), key="inv_chip", on_change=_use_example,
             label_visibility="collapsed")

    prompt = (st.session_state.get("inv_prompt") or "").strip()
    if not prompt:
        st.markdown(C.empty_state("Ask a question in plain English or pick an example. Results become live filters, "
                                  "an executive summary and the exact SQL that ran."), unsafe_allow_html=True)
        return
    with st.spinner("Interpreting..." if not use_ai else "Interpreting (local model if needed)..."):
        interp = _interpret(prompt, bool(use_ai), ctx.pack.key)
    source = ctx.source if ctx.is_large else ctx.frame
    with st.spinner("Querying the ledger..."):
        result = Q.run_query(source, interp.spec, ctx.pack, max_rows=MAX_ROWS if ctx.is_large else None)
    engine = f"Local AI · {status.model}" if interp.source == "llm" else "Deterministic parser"
    filters = Q.describe_spec(result.spec, ctx.pack) or ["No filters recognised - showing the full ledger"]
    st.markdown(C.chips([f"Interpreter: {engine}"], cls="accent") + C.chips(filters, cls=""), unsafe_allow_html=True)
    st.markdown(C.callout("Executive summary", result.summary), unsafe_allow_html=True)

    if result.kind == "filter" and not result.frame.empty:
        _filter_result(ctx, result)
    elif result.kind == "top_accounts" and not result.frame.empty:
        _accounts_result(ctx, result)
    elif result.kind == "compare" and not result.frame.empty:
        _compare_result(ctx, result)

    with st.expander("Executed SQL (DuckDB)", expanded=False, icon=":material/code:"):
        st.code(result.sql, language="sql")
        st.caption(interp.detail + " The prompt is parsed into a whitelisted spec and compiled with escaped literals.")
