"""Small HTML building blocks for the console (all values are escaped)."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

from ui.theme import TIER_GLYPHS, Palette


@dataclass
class Kpi:
    label: str
    value: str
    foot: str = ""
    delta: str | None = None
    direction: str = "flat"          # up | down | flat  (colour = good/bad, not raw sign)
    accent: str | None = None
    unit: str | None = None
    help: str | None = None


def kpi_bento(cards: list[Kpi]) -> str:
    items = []
    for k in cards:
        style = f' style="--kpi-accent:{k.accent}"' if k.accent else ""
        arrow = {"up": "▲", "down": "▼"}.get(k.direction, "■")
        delta = (f'<span class="delta {k.direction}">{arrow} {escape(k.delta)}</span>'
                 if k.delta else "")
        unit = f" <small>{escape(k.unit)}</small>" if k.unit else ""
        title = f' title="{escape(k.help)}"' if k.help else ""
        compact = " compact" if len(k.value) > 9 else ""
        items.append(
            f'<div class="kpi"{style}{title}><div class="kpi-label"><span>{escape(k.label)}</span></div>'
            f'<div class="kpi-value{compact}">{escape(k.value)}{unit}</div>'
            f'<div class="kpi-foot">{delta}<span>{escape(k.foot)}</span></div></div>'
        )
    return '<div class="bento">' + "".join(items) + "</div>"


def header(title: str, subtitle: str, pills: list[tuple[str, str]]) -> str:
    """pills: list of (text, css-class) e.g. [("Live", "live"), ("Demo dataset", "accent")]."""
    pill_html = "".join(
        f'<span class="pill {escape(cls)}">' + ('<span class="dot"></span>' if cls == "live" else "")
        + f"{escape(text)}</span>"
        for text, cls in pills
    )
    return (
        '<div class="hdr-row"><div class="hdr-logo">CT</div>'
        f'<div><div class="hdr-title">{escape(title)}</div><div class="hdr-sub">{escape(subtitle)}</div></div>'
        f'<div class="hdr-meta">{pill_html}</div></div>'
    )


def callout(kicker: str, body: str, allow_html: bool = False) -> str:
    content = body if allow_html else escape(body)
    return f'<div class="callout"><span class="kicker">{escape(kicker)}</span>{content}</div>'


def chips(items: list[str], cls: str = "accent") -> str:
    if not items:
        return ""
    return '<div class="chips">' + "".join(
        f'<span class="pill {cls}">{escape(i)}</span>' for i in items) + "</div>"


def tier_badge(tier: str) -> str:
    t = str(tier)
    return f'<span class="tier-badge tier-{escape(t.lower())}">{TIER_GLYPHS.get(t, "")} {escape(t)}</span>'


def panel_title(title: str, sub: str = "") -> str:
    sub_html = f'<div class="panel-sub">{escape(sub)}</div>' if sub else ""
    return f'<div class="panel-anchor"></div><div class="panel-title">{escape(title)}</div>{sub_html}'


def empty_state(text: str) -> str:
    return f'<div class="empty">{escape(text)}</div>'


def reason_box(text: str) -> str:
    return f'<div class="reason">{escape(text)}</div>'


def tier_legend(p: Palette) -> str:
    return '<div class="legend-note">' + " &nbsp; ".join(
        f'<span style="color:{c}">{TIER_GLYPHS[t]}</span> {t}' for t, c in p.tiers.items()) + "</div>"


def page_hero(title: str, subtitle: str, kicker: str = "") -> str:
    """Per-page title block: kicker, gradient title and one-line purpose."""
    k = f'<div class="hero-kicker">{escape(kicker)}</div>' if kicker else ""
    return (f'<div class="page-hero">{k}<div class="hero-title">{escape(title)}</div>'
            f'<div class="hero-sub">{escape(subtitle)}</div></div>')


def sidebar_brand() -> str:
    return ('<div class="side-brand"><div class="hdr-logo">CT</div><div><div class="side-title">Control Testing'
            '</div><div class="side-sub">Audit · Fraud · Model risk</div></div></div>')


def stat_rows(items: list[tuple[str, str]]) -> str:
    """Two-column label/value list for side panels."""
    return '<div class="stat-rows">' + "".join(
        f'<div class="stat-row"><span>{escape(k)}</span><b>{escape(v)}</b></div>' for k, v in items) + "</div>"


def tier_counts(counts: dict[str, int]) -> str:
    return "".join(f"<div class='stat-row'>{tier_badge(t)}<b>{n:,}</b></div>" for t, n in counts.items() if n)


STATUS_GLYPHS = {"pass": "✔", "warn": "▲", "fail": "✖", "info": "●"}


def status_badge(status: str) -> str:
    s = str(status).lower()
    return f'<span class="status status-{escape(s)}">{STATUS_GLYPHS.get(s, "●")} {escape(s.upper())}</span>'


def insight(title: str, body: str, tone: str = "accent") -> str:
    """Compact finding card (tone: accent | good | warn | bad)."""
    return (f'<div class="insight insight-{escape(tone)}"><div class="insight-title">{escape(title)}</div>'
            f'<div class="insight-body">{escape(body)}</div></div>')
