"""
Session persistence and the light/dark theme bridge.

Streamlit stores the viewer's theme choice in the browser (localStorage key
`stActiveTheme-<path>-v2`) and exposes the active theme server-side through
`st.context.theme.type`. The in-app toggle writes that key from a same-origin
component and reloads the page; because a reload starts a new Streamlit session,
selected session state is snapshotted in a process-local store keyed by a `sid`
URL query parameter and restored after the reload (nothing is written to disk).
"""

from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict

import streamlit as st

MAX_SESSIONS = 64
THEME_CACHE_VERSION = 2


@st.cache_resource(show_spinner=False)
def _store() -> "OrderedDict[str, dict]":
    return OrderedDict()


def _sid() -> str:
    sid = st.query_params.get("sid")
    if not sid or len(sid) > 40 or not sid.replace("-", "").isalnum():
        sid = uuid.uuid4().hex[:16]
        st.query_params["sid"] = sid
    return sid


def restore_session(keys: list[str]) -> None:
    """On the first run of a session, restore a snapshot saved before a reload."""
    if st.session_state.get("_restored"):
        return
    st.session_state["_restored"] = True
    snap = _store().get(_sid())
    if snap:
        for k in keys:
            if k in snap and k not in st.session_state:
                st.session_state[k] = snap[k]


def persist_session(keys: list[str]) -> None:
    store = _store()
    sid = _sid()
    store[sid] = {k: st.session_state[k] for k in keys if k in st.session_state}
    store[sid]["_ts"] = time.time()
    store.move_to_end(sid)
    while len(store) > MAX_SESSIONS:
        store.popitem(last=False)


def active_mode() -> str:
    """'dark' or 'light' as currently rendered by the browser (dark if unknown)."""
    try:
        mode = st.context.theme.type
    except Exception:
        mode = None
    return mode if mode in ("dark", "light") else "dark"


def theme_bridge(target: str | None = None) -> None:
    """Invisible same-origin component that defaults first visits to dark and applies toggles.

    target=None  -> only set "Dark" if the viewer has never chosen a theme.
    target="light"/"dark" -> store that choice and reload to apply it natively.
    """
    # `want` comes from a closed set ("Light" / "Dark" / ""), never from user input, so the
    # static script is safe to run with same-origin access.
    want = json.dumps({"light": "Light", "dark": "Dark"}.get(target or "", ""))
    st.iframe(
        f"""<script>
        (function() {{
          try {{
            const w = window.parent;
            const key = 'stActiveTheme-' + w.location.pathname + '-v{THEME_CACHE_VERSION}';
            const want = {want};
            const current = w.localStorage.getItem(key);
            if (want) {{
              if (current !== JSON.stringify(want)) {{
                w.localStorage.setItem(key, JSON.stringify(want));
                w.location.reload();
              }}
            }} else if (current === null) {{
              w.localStorage.setItem(key, JSON.stringify('Dark'));
              w.location.reload();
            }}
          }} catch (e) {{ /* sandboxed or storage blocked: keep the current theme */ }}
        }})();
        </script>""",
        height=1,
    )
