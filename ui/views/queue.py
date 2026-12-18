"""Case queue: the prioritised exception worklist with rationale, export and AI case narratives."""

from __future__ import annotations

import streamlit as st

from src import llm
from ui import components as C
from ui import theme
from ui.context import Ctx, guarded, selected_ids
from ui.views.investigate import column_config, queue_columns


def narrative_panel(ctx: Ctx, row: dict, key: str) -> None:
    """Case narrative for one transaction: streamed from the local model, or the deterministic template."""
    status = llm.status()
    label = f"Draft case narrative with {status.model}" if status.available else "Draft case narrative (template)"
    if st.button(label, icon=":material/auto_awesome:", key=f"narr_{key}", type="secondary"):
        with st.container(border=True):
            out, source = llm.narrate_case(row, ctx.pack, stream=True)
            if source == "llm":
                st.caption(f":material/memory: Generated locally by {status.model} from the case facts only")
                try:
                    st.write_stream(out)
                except Exception:  # model stopped mid-stream: fall back without losing the case
                    st.markdown(llm.fallback_case_narrative(row, ctx.pack))
            else:
                st.caption(":material/description: Deterministic template (local model offline)")
                st.markdown(out)


@guarded("Case Queue")
def render(ctx: Ctx) -> None:
    st.markdown(C.page_hero("Case queue",
                            "Every exception ranked by triage score with a plain-English audit rationale. Select a row "
                            "to open it, draft a case narrative, or export the worklist.", kicker="Operations"),
                unsafe_allow_html=True)
    sel = selected_ids()
    c1, c2, c3 = st.columns([3, 2, 1.2], vertical_alignment="bottom")
    text_q = c1.text_input("Search audit rationale", placeholder="e.g. drain, mule, structuring, off-hours",
                           key="q_text")
    only_sel = c2.toggle(f"Only my selection ({len(sel):,})", value=bool(sel), disabled=not sel, key="q_only_sel")
    show_gt = c3.toggle("Ground truth", value=False, disabled=not ctx.has_labels, key="q_gt",
                        help="Validation label; not available in production.")
    q = ctx.view
    if only_sel and sel:
        q = q[q["txn_id"].isin(sel)]
    if text_q.strip():
        q = q[q["audit_reason"].str.contains(text_q.strip(), case=False, regex=False)]

    counts = q["risk_tier"].value_counts().reindex(theme.TIER_ORDER, fill_value=0)
    st.markdown(f"<div class='chips'><span class='pill accent'>{len(q):,} exceptions</span>"
                + "".join(f"<span style='margin-right:6px'>{C.tier_badge(t)} {n:,}</span>"
                          for t, n in counts.items() if n) + "</div>", unsafe_allow_html=True)
    if ctx.is_large:
        st.caption(":material/info: Large ledger: the queue holds every Critical/High case plus the top Medium cases "
                   "and samples. Use Investigate to query all rows.")
    if q.empty:
        st.markdown(C.empty_state("No exceptions match. Clear the search or relax the sidebar filters."),
                    unsafe_allow_html=True)
        return
    cols = [c for c in queue_columns(ctx) if c in q.columns]
    if show_gt:
        cols += [c for c in ("ground_truth_anomaly", "anomaly_type") if c in q.columns]
    table = q[cols].head(20_000).copy()
    table["risk_tier"] = table["risk_tier"].map(lambda t: f"{theme.TIER_GLYPHS.get(t, '')} {t}")
    table["rules_triggered"] = table["rules_triggered"].replace("", "-")
    event = st.dataframe(table, hide_index=True, height=520, on_select="rerun", selection_mode="single-row",
                         key="queue_df", column_config=column_config(ctx))
    if len(q) > len(table):
        st.caption(f"Showing the top {len(table):,} of {len(q):,} exceptions; the export contains all of them.")
    st.download_button("Download case queue (CSV)", q[cols].to_csv(index=False).encode("utf-8"),
                       file_name="case_queue.csv", mime="text/csv", type="primary", icon=":material/download:")

    rows = event.selection.rows if event else []
    if rows:
        r = q.iloc[rows[0]]
        ent = ctx.pack.entity_column
        st.session_state["deep_entity"], st.session_state["deep_txn"] = r[ent], r["txn_id"]
        with st.container(border=True):
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.markdown(f"{C.tier_badge(r['risk_tier'])} &nbsp; **{r['txn_id']}** · ${r['amount']:,.2f} · "
                       f"triage **{r['triage_score']:.0f}**", unsafe_allow_html=True)
            if b.button(f"Open {r[ent]} in Entity 360", icon=":material/person_search:", width="stretch"):
                st.switch_page(st.session_state["_pages"]["entity"])
            st.markdown(C.reason_box(r["audit_reason"] or "No exception rationale."), unsafe_allow_html=True)
            narrative_panel(ctx, r.to_dict(), "queue")
