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
def _store() -> OrderedDict[str, dict]:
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


def theme_bridge(target: str | None = None, page_slugs: list[str] | None = None) -> None:
    """Invisible same-origin component that defaults first visits to dark and applies toggles.

    target=None  -> only set "Dark" if the viewer has never chosen a theme.
    target="light"/"dark" -> store that choice and reload to apply it natively.

    Streamlit keys the stored theme by the URL path the app was first loaded on, so with
    multiple pages the choice is written for the app root and every page path.
    """
    # `want` and the slugs come from closed, server-side sets (never user input), so the
    # static script is safe to run with same-origin access.
    want = json.dumps({"light": "Light", "dark": "Dark"}.get(target or "", ""))
    slugs = json.dumps([s for s in (page_slugs or []) if s.replace("_", "").replace("-", "").isalnum()])
    st.iframe(
        f"""<script>
        (function() {{
          try {{
            const w = window.parent;
            const slugs = {slugs};
            let path = w.location.pathname.replace(/[/]+$/, "");
            for (const s of slugs) {{ if (path.endsWith('/' + s)) {{ path = path.slice(0, -s.length - 1); break; }} }}
            const root = (path || '') + '/';
            const paths = [root, ...slugs.map(s => root + s)];
            const keyFor = p => 'stActiveTheme-' + p + '-v{THEME_CACHE_VERSION}';
            const here = keyFor(w.location.pathname);
            const want = {want};
            if (want) {{
              const value = JSON.stringify(want);
              let changed = false;
              for (const p of paths.concat([w.location.pathname])) {{
                if (w.localStorage.getItem(keyFor(p)) !== value) {{
                  w.localStorage.setItem(keyFor(p), value); changed = true;
                }}
              }}
              if (changed) w.location.reload();
            }} else if (w.localStorage.getItem(here) === null) {{
              const prior = paths.map(p => w.localStorage.getItem(keyFor(p))).find(v => v !== null);
              const value = prior || JSON.stringify('Dark');
              for (const p of paths.concat([w.location.pathname])) w.localStorage.setItem(keyFor(p), value);
              w.location.reload();
            }}
          }} catch (e) {{ /* sandboxed or storage blocked: keep the current theme */ }}
        }})();
        </script>""",
        height=1,
    )
