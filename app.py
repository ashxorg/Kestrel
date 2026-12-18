"""
Fraud Check: spot risky payments with simple rules and AI.

    streamlit run app.py          (or: python run_app.py)

Serves every scored dataset the registry finds - the retail demo (`./run.sh`), the
PaySim mobile-money run (`python -m src.paysim`) and anything uploaded through
"Your Data" - across nine pages: overview, investigations, case queue, entity 360,
model lab, what-if lab, data pipeline & quality, AI copilot and bring-your-own-data.
"""

from __future__ import annotations

import streamlit as st

from src import llm
from ui import context, state, theme
from ui.views import byod, copilot, entity, investigate, model_lab, overview, pipeline, queue, whatif

st.set_page_config(page_title="Fraud Check", page_icon=":material/account_balance:", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = [  # (key, module, title, icon, url path)
    ("overview", overview, "Overview", ":material/space_dashboard:", "overview"),
    ("investigate", investigate, "Ask a Question", ":material/manage_search:", "investigate"),
    ("queue", queue, "Review List", ":material/fact_check:", "queue"),
    ("entity", entity, "Account Lookup", ":material/person_search:", "entity"),
    ("lab", model_lab, "How Accurate?", ":material/biotech:", "model-lab"),
    ("whatif", whatif, "Try Changes", ":material/tune:", "what-if"),
    ("pipeline", pipeline, "Data Checks", ":material/account_tree:", "pipeline"),
    ("copilot", copilot, "AI Assistant", ":material/auto_awesome:", "copilot"),
    ("byod", byod, "Your Data", ":material/upload_file:", "your-data"),
]
SLUGS = [p[4] for p in PAGES]

# ---- bootstrap: session restore, theme, styles ------------------------------------------
state.restore_session(context.PERSIST_KEYS)
MODE = state.active_mode()
P = theme.palette(MODE)
st.markdown(theme.css(P), unsafe_allow_html=True)
st.markdown("<style>.st-key-theme_bridge{display:none}</style>", unsafe_allow_html=True)
with st.container(key="theme_bridge"):
    state.theme_bridge(st.session_state.pop("theme_target", None), SLUGS)

ctx = context.build(MODE, P, SLUGS)


def _page(module, key: str):
    def run() -> None:
        if module is byod:
            module.render(ctx)
        elif ctx is None:
            context.no_data_screen(P)
        else:
            module.render(ctx)
    run.__name__ = f"page_{key}"
    return run


pages = {key: st.Page(_page(module, key), title=title, icon=icon, url_path=slug, default=(key == "overview"))
         for key, module, title, icon, slug in PAGES}
st.session_state["_pages"] = pages
nav = st.navigation(list(pages.values()), position="top")

if ctx is not None:
    status = llm.status()
    context.header(ctx, f"AI assistant · {status.model}" if status.available else "AI assistant off (basic answers on)")
nav.run()

state.persist_session(context.PERSIST_KEYS)
