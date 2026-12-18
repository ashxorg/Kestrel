"""AI Assistant: a free AI on this computer that summarises, answers and writes - using only this data's facts."""

from __future__ import annotations

import threading

import duckdb
import streamlit as st

from src import llm
from ui import components as C
from ui.context import Ctx, guarded

SUGGESTIONS = ["How many fewer cases do staff have to review?",
               "Which approach catches the most fraud?",
               "What should I be careful about with these results?",
               "How many staff hours does this save each year?"]


@st.cache_resource(show_spinner=False)
def _warmed() -> dict:
    return {"started": False}


def _warm_in_background() -> None:
    """Load the model into memory once per server so the first answer is quick."""
    flag = _warmed()
    if not flag["started"]:
        flag["started"] = True
        threading.Thread(target=llm.warm, daemon=True).start()


def _status_card(ctx: Ctx, st_: llm.OllamaStatus) -> None:
    with st.container(border=True):
        st.markdown(C.panel_title("The AI on this computer",
                                  "Runs here through the free Ollama app · nothing leaves this computer, no cost"),
                    unsafe_allow_html=True)
        rows = [("Status", "Ready" if st_.available else "Not running"), ("Address", st_.host),
                ("AI in use", st_.model or "-"), ("AIs installed", ", ".join(st_.models) or "-")]
        st.markdown(C.stat_rows(rows), unsafe_allow_html=True)
        if not st_.available:
            st.warning(st_.detail, icon=":material/power_off:")
            st.code("# install the free app from https://ollama.com, then:\nollama pull qwen2.5:3b\nollama serve",
                    language="bash")
            st.caption("Everything here still works without the AI - you get simpler, ready-made answers instead.")
        else:
            st.caption("Safety: the AI only sees a short fact sheet about these results (or one payment), its "
                       "answers are checked, and it is set to give the same answer every time.")
        if st.button("Check again", icon=":material/refresh:", width="stretch"):
            llm.status(refresh=True)
            st.rerun()


def _stream_or_text(out, source: str) -> str:
    if source == "llm":
        try:
            return st.write_stream(out)
        except Exception:
            st.warning("The AI stopped responding, so here is the ready-made summary instead.",
                       icon=":material/warning:")
            return ""
    st.markdown(out)
    return out


@guarded("AI Assistant")
def render(ctx: Ctx) -> None:
    status = llm.status()
    if status.available:
        _warm_in_background()
    st.markdown(C.page_hero("AI assistant",
                            "Get a short summary for managers, ask questions about the results, or have a case "
                            "write-up drafted - by a free AI running on this computer, using only this data.",
                            kicker="Private AI"), unsafe_allow_html=True)
    left, right = st.columns([2.4, 1], gap="medium")
    with right:
        _status_card(ctx, status)
        with st.container(border=True):
            st.markdown(C.panel_title("Write up a case", "Draft a short case write-up for any payment"),
                        unsafe_allow_html=True)
            default = st.session_state.get("deep_txn") or ""
            txn = st.text_input("Payment ID", value=default, max_chars=32, key="cop_txn",
                                placeholder="e.g. PS00000969")
            if st.button("Write it up", icon=":material/edit_note:", width="stretch", disabled=not txn.strip()):
                tid = txn.strip()
                with duckdb.connect() as con:
                    rows = con.execute("SELECT * FROM read_parquet(?) WHERE txn_id = ? LIMIT 1",
                                       [ctx.source.as_posix(), tid]).df()
                if rows.empty:
                    st.error(f"{tid} is not in {ctx.ds.name}.", icon=":material/search_off:")
                else:
                    row = rows.iloc[0].to_dict()
                    st.markdown(f"{C.tier_badge(row['risk_tier'])} &nbsp; ${row['amount']:,.2f} · risk score "
                                f"{row['triage_score']:.0f}", unsafe_allow_html=True)
                    _stream_or_text(*llm.narrate_case(row, ctx.pack, stream=True))

    with left:
        with st.container(border=True):
            a, b = st.columns([3, 1.3], vertical_alignment="center")
            a.markdown(C.panel_title("Summary for managers", "A short, plain summary of what these results show"),
                       unsafe_allow_html=True)
            go = b.button("Write summary", icon=":material/auto_awesome:", type="primary", width="stretch")
            if go:
                cap = f"Written on this computer by {status.model}" if status.available else \
                    "Ready-made summary (AI not running)"
                st.caption(f":material/memory: {cap} · uses only the saved results")
                _stream_or_text(*llm.executive_briefing(ctx.metrics, stream=True))
            else:
                st.caption("Uses only the accuracy results, case counts and risk levels - nothing else.")

        with st.container(border=True):
            st.markdown(C.panel_title("Ask about the results", "Answers come only from these results; to search "
                                      "for particular payments, use Ask a Question"), unsafe_allow_html=True)
            history = st.session_state.setdefault("chat_history", {}).setdefault(ctx.key, [])
            pick = st.pills("Suggestions", SUGGESTIONS, key="cop_suggest", label_visibility="collapsed")
            for msg in history[-12:]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            question = st.chat_input("Ask about accuracy, workload, time saved, things to watch out for...",
                                     key="cop_input")
            question = question or (pick if pick and st.session_state.get("_cop_last_pick") != pick else None)
            if pick:
                st.session_state["_cop_last_pick"] = pick
            if question:
                history.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    text = _stream_or_text(*llm.answer_question(question, ctx.metrics, stream=True))
                history.append({"role": "assistant", "content": text or "(no answer)"})
            if history and st.button("Clear conversation", icon=":material/delete_sweep:"):
                history.clear()
                st.rerun()
