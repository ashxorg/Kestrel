"""Ask a Question: plain-English questions -> checked search -> the exact database query, shown for audit."""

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
        "txn_id": "Payment ID", "risk_tier": st.column_config.TextColumn("Risk level", width="small"),
        "triage_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.0f"),
        "account_id": "Account" if ctx.pack.key == "retail" else "Sender", "counterparty_id": "Receiver",
        "amount": st.column_config.NumberColumn("Amount", format="dollar"),
        "rules_triggered": "Rules broken", "audit_reason": st.column_config.TextColumn("Why it was flagged",
                                                                                         width="large"),
        "ml_anomaly_score": st.column_config.NumberColumn("Unusual activity", format="%.0f"),
        "ml_fraud_score": st.column_config.NumberColumn("AI fraud score", format="%.0f"),
        "ml_behaviour_score": st.column_config.NumberColumn("AI score (no balances)", format="%.0f"),
        "timestamp": st.column_config.DatetimeColumn("When", format="YYYY-MM-DD HH:mm"),
        "merchant_category": ctx.pack.category_label, "channel": "How paid", "country": "Country",
        "ground_truth_anomaly": st.column_config.CheckboxColumn("Known fraud"), "anomaly_type": "Kind of fraud",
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
        st.markdown(C.panel_title("Where the matches sit", "Matching payments highlighted among all flagged payments"),
                    unsafe_allow_html=True)
        context = pd.concat([ctx.frame[ctx.frame["is_exception"] == 1], frame]).drop_duplicates("txn_id")
        context["risk_tier"] = context["risk_tier"].astype(str)
        st.plotly_chart(charts.scatter_amount_vs_ml(context, P, highlight=ids, y_col=y_col, y_label=y_label),
                        key="inv_scatter", config=PLOT)
    with right, st.container(border=True):
        st.markdown(C.panel_title("What was found", f"{result.total_matches or len(frame):,} matching payments"),
                    unsafe_allow_html=True)
        counts = frame["risk_tier"].astype(str).value_counts().reindex(theme.TIER_ORDER, fill_value=0)
        st.markdown(C.tier_counts(counts.to_dict()), unsafe_allow_html=True)
        st.markdown(C.stat_rows([("Money involved (rows shown)", f"${frame['amount'].sum():,.0f}"),
                                 (f"{ctx.pack.entity_label}s", f"{frame[ent].nunique():,}"),
                                 ("Average risk score", f"{frame['triage_score'].mean():.0f}")]),
                    unsafe_allow_html=True)
        if st.button(f"Add {len(ids):,} matches to the Review List", icon=":material/playlist_add_check:",
                     width="stretch", type="primary"):
            st.session_state["selected_txns"] = list(result.matched_txn_ids)
            st.session_state["_last_pick"] = None
            st.toast("Added - open the Review List to see them.", icon=":material/check:")
        top = frame.iloc[0]
        if st.button(f"Look up {top[ent]}", icon=":material/person_search:", width="stretch"):
            st.session_state["deep_entity"], st.session_state["deep_txn"] = top[ent], top["txn_id"]
            st.switch_page(st.session_state["_pages"]["entity"])

    cols = [c for c in queue_columns(ctx) if c in frame.columns]
    shown = frame[cols].head(1000).copy()
    shown["risk_tier"] = shown["risk_tier"].astype(str).map(lambda t: f"{theme.TIER_GLYPHS.get(t, '')} {t}")
    st.dataframe(shown.style.map(_tier_style(P), subset=["risk_tier"]), hide_index=True, height=420,
                 column_config=column_config(ctx))
    if (result.total_matches or 0) > len(shown):
        st.caption(f"Showing the {len(shown):,} riskiest of {result.total_matches:,} matches.")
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
        st.markdown(C.panel_title(f"{ctx.pack.entity_label}s", "Pick one to look it up"), unsafe_allow_html=True)
        aliases = {c.alias: c.label for c in ctx.pack.controls}
        cfg = {c: aliases.get(c, _human(c)) for c in frame.columns}
        cfg.update({ent: ctx.pack.entity_label, "priority_cases": "High-risk payments", "transactions": "Payments",
                    "exceptions": "Flagged",
                    "max_triage": st.column_config.ProgressColumn("Peak triage", min_value=0, max_value=100,
                                                                  format="%.0f"),
                    "total_amount": st.column_config.NumberColumn("Volume", format="dollar")})
        st.dataframe(frame, hide_index=True, height=360, column_config=cfg)
        pick = st.selectbox(ctx.pack.entity_label, frame[ent].tolist(), key="inv_acct_pick")
        if st.button("Look up this account", icon=":material/person_search:", width="stretch"):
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
        st.markdown(C.panel_title("How the approaches compare",
                                  "Worked out just now for the payments in your question"),
                    unsafe_allow_html=True)
        records = frame.astype(object).where(frame.notna(), None).to_dict("records")
        st.plotly_chart(charts.benchmark_chart({"comparison": records}, ctx.P), key="inv_bench", config=PLOT)
        cfg = {c: _human(c) for c in frame.columns}
        cfg.update({"approach": "Approach", "flagged": st.column_config.NumberColumn("Alerts", format="localized"),
                    "precision": st.column_config.NumberColumn("Alerts that were fraud", format="percent"),
                    "recall": st.column_config.NumberColumn("Fraud caught", format="percent"),
                    "f1": st.column_config.NumberColumn("Overall score", format="%.2f")})
        st.dataframe(frame, hide_index=True, column_config=cfg)


@guarded("Ask a Question")
def render(ctx: Ctx) -> None:
    st.markdown(C.page_hero("Ask a question",
                            "Type a question in everyday words and get the answer from all "
                            f"{ctx.metrics.get('dataset', {}).get('transactions', 0):,} payments - with a short "
                            "summary, a chart and the list of matching payments.", kicker="Search"),
                unsafe_allow_html=True)
    status = llm.status()
    with st.form("inv_form", border=False):
        c1, c2, c3 = st.columns([6, 1.6, 1], vertical_alignment="bottom")
        c1.text_input("Your question", key="inv_prompt", max_chars=llm.MAX_PROMPT_CHARS,
                      placeholder=f"e.g. {Q.example_prompts(ctx.pack)[0]}", label_visibility="collapsed")
        use_ai = c2.toggle("AI help", value=status.available, disabled=not status.available, key="inv_ai",
                           help=("Most questions are understood instantly. For unusual wording, the AI running on "
                                 "this computer helps out." if status.available else status.detail))
        c3.form_submit_button("Search", icon=":material/search:", type="primary", width="stretch")
    st.pills("Examples", Q.example_prompts(ctx.pack), key="inv_chip", on_change=_use_example,
             label_visibility="collapsed")

    prompt = (st.session_state.get("inv_prompt") or "").strip()
    if not prompt:
        st.markdown(C.empty_state("Type a question or click one of the examples above."), unsafe_allow_html=True)
        return
    with st.spinner("Understanding your question..."):
        interp = _interpret(prompt, bool(use_ai), ctx.pack.key)
    source = ctx.source if ctx.is_large else ctx.frame
    with st.spinner("Searching the payments..."):
        result = Q.run_query(source, interp.spec, ctx.pack, max_rows=MAX_ROWS if ctx.is_large else None)
    engine = f"Understood with AI help ({status.model})" if interp.source == "llm" else "Understood instantly"
    filters = Q.describe_spec(result.spec, ctx.pack) or ["Didn't spot any filters - showing all payments"]
    st.markdown(C.chips([engine], cls="accent") + C.chips(filters, cls=""), unsafe_allow_html=True)
    st.markdown(C.callout("Summary", result.summary), unsafe_allow_html=True)

    if result.kind == "filter" and not result.frame.empty:
        _filter_result(ctx, result)
    elif result.kind == "top_accounts" and not result.frame.empty:
        _accounts_result(ctx, result)
    elif result.kind == "compare" and not result.frame.empty:
        _compare_result(ctx, result)

    with st.expander("For technical readers: the database query that ran", expanded=False, icon=":material/code:"):
        st.code(result.sql, language="sql")
        st.caption("Your words are never run directly - they are turned into a safe, checked search first.")
