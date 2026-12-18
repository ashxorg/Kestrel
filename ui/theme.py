"""
Design tokens, CSS and Plotly styling for the audit console.

Two modes share one structure. Risk-tier colours were validated with a palette
checker against each surface (lightness band, chroma, colour-vision-deficiency
separation, contrast). In dark mode crimson vs amber sits in the 6-8 CVD warn band,
so tiers are *always* double-encoded: colour + marker shape + text label.
"""

from __future__ import annotations

from dataclasses import dataclass

TIER_ORDER = ["Critical", "High", "Medium", "Low"]
TIER_SYMBOLS = {"Critical": "diamond", "High": "triangle-up", "Medium": "circle", "Low": "square"}
TIER_GLYPHS = {"Critical": "◆", "High": "▲", "Medium": "●", "Low": "■"}


@dataclass(frozen=True)
class Palette:
    mode: str
    bg: str
    surface: str
    surface_2: str
    border: str
    text: str
    text_2: str
    text_3: str
    grid: str
    axis: str
    accent: str
    accent_soft: str
    good: str
    bad: str
    tiers: dict
    series: tuple            # validated categorical slots (benchmark metrics)
    neutral: str             # "false positive" / de-emphasised series
    sequential: tuple        # light -> dark magnitude ramp (heatmaps)
    glass: str
    shadow: str


DARK = Palette(
    mode="dark",
    bg="#0b1220", surface="#111a2e", surface_2="#16213a",
    border="rgba(148,163,184,0.16)",
    text="#e2e8f0", text_2="#94a3b8", text_3="#64748b",
    grid="#1c2740", axis="#334155",
    accent="#4c8dff", accent_soft="rgba(76,141,255,0.14)",
    good="#34d399", bad="#f87171",
    tiers={"Critical": "#ef4f68", "High": "#d4860f", "Medium": "#7c83f5", "Low": "#12b3a0"},
    series=("#338ced", "#e76624", "#00a888"),
    neutral="#64748b",
    sequential=("#131c31", "#1d2c52", "#2b3f7a", "#4054a8", "#5f6fd6", "#8b97f2", "#c3caff"),
    glass="rgba(17,26,46,0.72)",
    shadow="0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px rgba(0,0,0,0.35)",
)

LIGHT = Palette(
    mode="light",
    bg="#f6f8fb", surface="#ffffff", surface_2="#f1f4f9",
    border="rgba(15,23,42,0.10)",
    text="#0f172a", text_2="#475569", text_3="#64748b",
    grid="#e8edf3", axis="#cbd5e1",
    accent="#1f6fd6", accent_soft="rgba(31,111,214,0.10)",
    good="#047857", bad="#b91c1c",
    tiers={"Critical": "#c8102e", "High": "#d97706", "Medium": "#4f46e5", "Low": "#0d9488"},
    series=("#257de0", "#f47230", "#00b894"),
    neutral="#94a3b8",
    sequential=("#eef2ff", "#d4dcfb", "#aab8f5", "#7f8fec", "#5b67d9", "#4146b8", "#2e2f86"),
    glass="rgba(255,255,255,0.78)",
    shadow="0 1px 2px rgba(15,23,42,0.06), 0 6px 18px rgba(15,23,42,0.06)",
)


def palette(mode: str | None) -> Palette:
    return LIGHT if mode == "light" else DARK


FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Consolas, monospace"


def css(p: Palette) -> str:
    """Global stylesheet: typography, cards, sticky header, badges, callouts."""
    tier_badges = "\n".join(
        f".tier-{t.lower()} {{ color: {c}; border-color: {c}55; background: {c}1a; }}"
        for t, c in p.tiers.items()
    )
    return f"""
<style>
:root {{
  --bg: {p.bg}; --surface: {p.surface}; --surface-2: {p.surface_2}; --border: {p.border};
  --text: {p.text}; --text-2: {p.text_2}; --text-3: {p.text_3}; --accent: {p.accent};
  --accent-soft: {p.accent_soft}; --good: {p.good}; --bad: {p.bad};
}}
html, body, [class*="css"] {{ font-family: {FONT}; font-feature-settings: "cv11", "ss01"; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1560px; }}
footer, #MainMenu {{ visibility: hidden; }}
h1, h2, h3, h4 {{ letter-spacing: -0.015em; }}

/* ---------- sticky header ---------- */
.st-key-app_header {{
  position: relative; z-index: 5;
  background: {p.glass}; backdrop-filter: saturate(160%) blur(14px);
  -webkit-backdrop-filter: saturate(160%) blur(14px);
  border: 1px solid var(--border); border-radius: 14px;
  padding: 0.65rem 1.0rem 0.55rem 1.0rem; box-shadow: {p.shadow};
}}
.hdr-row {{ display: flex; align-items: center; gap: 0.9rem; flex-wrap: wrap; }}
.hdr-logo {{
  width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--accent), {p.tiers['Medium']});
  color: #fff; font-weight: 800; font-size: 0.95rem; letter-spacing: 0.02em;
}}
.hdr-title {{ font-size: 1.18rem; font-weight: 750; color: var(--text); line-height: 1.15; }}
.hdr-sub {{ font-size: 0.80rem; color: var(--text-2); margin-top: 2px; }}
.hdr-meta {{ margin-left: auto; display: flex; gap: 0.45rem; flex-wrap: wrap; align-items: center; }}

/* ---------- pills / badges ---------- */
.pill {{
  display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.16rem 0.6rem;
  border-radius: 999px; border: 1px solid var(--border); background: var(--surface-2);
  color: var(--text-2); font-size: 0.74rem; font-weight: 600; white-space: nowrap;
}}
.pill .dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--good);
  box-shadow: 0 0 0 3px {p.good}22; }}
.pill.accent {{ color: var(--accent); background: var(--accent-soft); border-color: {p.accent}40; }}
.tier-badge {{ display: inline-flex; gap: 0.3rem; align-items: center; padding: 0.1rem 0.5rem;
  border-radius: 6px; border: 1px solid; font-size: 0.74rem; font-weight: 700; }}
{tier_badges}

/* ---------- KPI bento ---------- */
.bento {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0.75rem; margin: 0.9rem 0 0.8rem; }}
@media (max-width: 1200px) {{ .bento {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (max-width: 700px)  {{ .bento {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.kpi {{
  position: relative; background: var(--surface); border: 1px solid var(--border);
  border-radius: 14px; padding: 0.85rem 0.95rem 0.8rem; box-shadow: {p.shadow}; overflow: hidden;
}}
.kpi::before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 2px;
  background: var(--kpi-accent, var(--accent)); opacity: 0.9; }}
.kpi-label {{ font-size: 0.72rem; font-weight: 650; color: var(--text-2); text-transform: uppercase;
  letter-spacing: 0.06em; display: flex; justify-content: space-between; gap: 0.4rem; }}
.kpi-value {{ font-size: 1.72rem; font-weight: 750; color: var(--text); margin-top: 0.3rem;
  line-height: 1.1; letter-spacing: -0.02em; }}
.kpi-value.compact {{ font-size: 1.28rem; padding-top: 0.32rem; white-space: nowrap; }}
.kpi-value small {{ font-size: 0.95rem; font-weight: 650; color: var(--text-2); }}
.kpi-foot {{ margin-top: 0.45rem; display: flex; gap: 0.4rem; align-items: center; flex-wrap: wrap;
  font-size: 0.74rem; color: var(--text-3); }}
.delta {{ display: inline-flex; align-items: center; gap: 0.2rem; padding: 0.08rem 0.42rem;
  border-radius: 6px; font-weight: 700; font-size: 0.72rem; }}
.delta.up   {{ color: var(--good); background: {p.good}1f; }}
.delta.down {{ color: var(--bad);  background: {p.bad}1f; }}
.delta.flat {{ color: var(--text-2); background: var(--surface-2); }}

/* ---------- panels & callouts ---------- */
.panel-title {{ font-size: 0.98rem; font-weight: 700; color: var(--text); margin: 0.2rem 0 0.1rem; }}
.panel-sub {{ font-size: 0.78rem; color: var(--text-2); margin-bottom: 0.35rem; }}
.callout {{
  border: 1px solid {p.accent}40; background: var(--accent-soft); border-left: 3px solid var(--accent);
  border-radius: 10px; padding: 0.75rem 0.95rem; color: var(--text);
  font-size: 0.9rem; line-height: 1.5; margin-bottom: 0.75rem;
}}
.callout b {{ color: var(--text); }}
.callout .kicker {{ font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent);
  font-weight: 750; display: block; margin-bottom: 0.2rem; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.35rem 0 0.2rem; }}
.reason {{ border: 1px solid var(--border); background: var(--surface-2); border-radius: 10px;
  padding: 0.7rem 0.85rem; font-size: 0.86rem; color: var(--text); line-height: 1.5; margin: 0.2rem 0 0.6rem; }}
.empty {{ text-align: center; padding: 2.2rem 1rem; color: var(--text-2); border: 1px dashed var(--border);
  border-radius: 12px; background: var(--surface); }}
.legend-note {{ font-size: 0.74rem; color: var(--text-3); }}

/* ---------- native element polish ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > .panel-anchor) {{ box-shadow: {p.shadow}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 0.25rem; border-bottom: 1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ padding: 0.55rem 0.9rem; font-weight: 600; }}
[data-testid="stSidebar"] .stMarkdown p {{ font-size: 0.86rem; }}
code, pre {{ font-family: {MONO} !important; }}
[data-testid="stExpander"] details {{ border-radius: 12px; }}

/* ---------- ambient background ---------- */
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1200px 520px at 8% -8%, {p.accent}{'1f' if p.mode == 'dark' else '14'}, transparent 60%),
    radial-gradient(900px 480px at 100% 0%, {p.tiers['Medium']}{'1a' if p.mode == 'dark' else '10'}, transparent 60%),
    var(--bg);
}}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); }}

/* ---------- top navigation ---------- */
header[data-testid="stHeader"] {{ background: {p.glass}; backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); height: auto; }}
[data-testid="stTopNavLink"], header a[href] {{ border-radius: 9px !important; font-weight: 600; }}

/* ---------- page hero ---------- */
.page-hero {{ margin: 1.0rem 0 0.4rem; }}
.hero-kicker {{ font-size: 0.70rem; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 0.2rem; }}
.hero-title {{ font-size: 1.85rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.12;
  background: linear-gradient(92deg, var(--text) 30%, {p.accent} 75%, {p.tiers['Medium']});
  -webkit-background-clip: text; background-clip: text; color: transparent; }}
.hero-sub {{ color: var(--text-2); font-size: 0.92rem; margin-top: 0.3rem; max-width: 980px; line-height: 1.5; }}

/* ---------- sidebar brand ---------- */
.side-brand {{ display: flex; gap: 0.7rem; align-items: center; margin: 0.1rem 0 0.9rem; }}
.side-title {{ font-weight: 800; color: var(--text); font-size: 1.0rem; letter-spacing: -0.01em; }}
.side-sub {{ color: var(--text-3); font-size: 0.74rem; }}

/* ---------- pill variants ---------- */
.pill.bad {{ color: var(--bad); background: {p.bad}1a; border-color: {p.bad}55; }}
.pill.bad .dot {{ background: var(--bad); }}
.pill.warn {{ color: {p.tiers['High']}; background: {p.tiers['High']}1a; border-color: {p.tiers['High']}55; }}
.pill.ai {{ color: {p.tiers['Medium']}; background: {p.tiers['Medium']}1a; border-color: {p.tiers['Medium']}55; }}

/* ---------- side panels ---------- */
.stat-rows {{ display: flex; flex-direction: column; gap: 0.1rem; margin: 0.2rem 0 0.5rem; }}
.stat-row {{ display: flex; justify-content: space-between; align-items: center; gap: 0.6rem;
  padding: 0.32rem 0; border-bottom: 1px dashed var(--border); font-size: 0.86rem; color: var(--text-2); }}
.stat-row:last-child {{ border-bottom: none; }}
.stat-row b {{ color: var(--text); font-variant-numeric: tabular-nums; }}
.status {{ display: inline-flex; gap: 0.3rem; align-items: center; padding: 0.08rem 0.5rem; border-radius: 6px;
  font-size: 0.72rem; font-weight: 750; border: 1px solid; }}
.status-pass {{ color: var(--good); border-color: {p.good}55; background: {p.good}14; }}
.status-warn {{ color: {p.tiers['High']}; border-color: {p.tiers['High']}55; background: {p.tiers['High']}14; }}
.status-fail {{ color: var(--bad); border-color: {p.bad}55; background: {p.bad}14; }}
.status-info {{ color: var(--text-2); border-color: var(--border); background: var(--surface-2); }}

/* ---------- insight cards ---------- */
.insights {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.75rem; margin: 0.4rem 0 0.9rem; }}
@media (max-width: 1100px) {{ .insights {{ grid-template-columns: 1fr; }} }}
.insight {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 0.85rem 1rem;
  box-shadow: {p.shadow}; border-top: 3px solid var(--accent); }}
.insight-good {{ border-top-color: var(--good); }}
.insight-warn {{ border-top-color: {p.tiers['High']}; }}
.insight-bad {{ border-top-color: var(--bad); }}
.insight-title {{ font-weight: 750; color: var(--text); font-size: 0.92rem; margin-bottom: 0.25rem; }}
.insight-body {{ color: var(--text-2); font-size: 0.84rem; line-height: 1.5; }}

/* ---------- chat ---------- */
[data-testid="stChatMessage"] {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; }}
</style>
"""


def plotly_layout(p: Palette, height: int = 380, **overrides) -> dict:
    """Recessive chrome: hairline grid, quiet axes, transparent surface."""
    axis = dict(gridcolor=p.grid, linecolor=p.axis, zeroline=False, tickfont=dict(color=p.text_2, size=11),
                title_font=dict(color=p.text_2, size=12), showspikes=False)
    layout = dict(
        height=height,
        font=dict(family=FONT, color=p.text, size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=12, t=36, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=p.text_2, size=11), title_text="", bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=p.surface, bordercolor=p.axis, font=dict(family=FONT, color=p.text, size=12)),
        xaxis=dict(axis), yaxis=dict(axis),
        colorway=list(p.series),
    )
    layout.update(overrides)
    return layout


def sequential_scale(p: Palette) -> list[list]:
    n = len(p.sequential) - 1
    return [[i / n, c] for i, c in enumerate(p.sequential)]
