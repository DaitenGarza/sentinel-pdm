"""HTML building blocks of the dashboard, styled by ``styles.css`` and animated by ``motion.js``.

Streamlit re-sends HTML on every rerun, and replaced HTML would replay its CSS entrance. Entrances
are therefore tied to the class ``is-intro``, which is only written on the first run of a page
visit (``begin_page`` / ``intro``). Later reruns show the end state at once, and only what changed
moves (digits roll, status text swaps).

Every function here escapes the text it is given; arguments documented as HTML are the exception.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import streamlit as st

from . import tokens as T

_HERE = Path(__file__).resolve().parent
_CSS = T.css_variables() + (_HERE / "styles.css").read_text(encoding="utf-8")
_JS = (_HERE / "motion.js").read_text(encoding="utf-8")

# st.html removes inline SVG, so icons are CSS masks (styles.css) and sparklines are SVG images.
ARROW = '<i class="sp-arrow" aria-hidden="true"></i>'
LOGO = '<i class="sp-logo" aria-hidden="true"></i>'


def esc(text: Any) -> str:
    return html.escape(str(text))


# --------------------------------------------------------------------------------------------
# page plumbing
# --------------------------------------------------------------------------------------------
def begin_page(page: str) -> str | None:
    """Stylesheet and motion runtime. Returns the tag of a pump the user clicked in HTML, if any."""
    ss = st.session_state
    ss["_ui_intro"] = ss.get("_ui_page") != page
    ss["_ui_page"] = page
    st.html(f"<style>{_CSS}</style>")
    # Registered on every run, not at import: the registry belongs to the Streamlit runtime, which can
    # be newer than this module (each AppTest starts its own). Registering the same code again is a no-op.
    motion = st.components.v2.component("sentinel_motion", js=_JS)
    result = motion(key="sp-motion", data={"reduced": bool(ss.get("_ui_reduced"))},
                    on_reduced_change=lambda: None, on_open_change=lambda: None)
    if getattr(result, "reduced", None) is not None:
        ss["_ui_reduced"] = bool(result.reduced)
    return getattr(result, "open", None)


def intro() -> bool:
    """True during the first run of a page visit."""
    return bool(st.session_state.get("_ui_intro"))


def reduced_motion() -> bool:
    """The browser's prefers-reduced-motion setting, reported by ``motion.js``."""
    return bool(st.session_state.get("_ui_reduced"))


def _cls(*names: str) -> str:
    return " ".join([n for n in names if n] + (["is-intro"] if intro() else []))


def reveal(step: int, name: str):
    """A container whose content enters at position ``step`` (1-5) of the page's stagger."""
    return st.container(key=f"rv{step}-{name}")


# --------------------------------------------------------------------------------------------
# type
# --------------------------------------------------------------------------------------------
def title(text: str, lede_html: str = "") -> None:
    """Page headline with a masked upward reveal, then one supporting sentence (HTML allowed)."""
    lede = f'<p class="sp-lede">{lede_html}</p>' if lede_html else ""
    st.html(f'<div class="{_cls()}"><h1 class="sp-title"><span class="sp-title-mask"><span>{esc(text)}</span></span></h1>{lede}</div>')


def section(text: str, note_html: str = "") -> None:
    """Section heading with more space above than below, and an optional note (HTML allowed)."""
    st.html(f'<div class="sp-section"><h2>{esc(text)}</h2>' + (f"<p>{note_html}</p>" if note_html else "") + "</div>")


# --------------------------------------------------------------------------------------------
# severity
# --------------------------------------------------------------------------------------------
def status_class(status: str) -> str:
    return f"is-{status.lower()}" if status in T.STATUS_COLORS else "is-offline"


def badge(status: str, swap_key: str | None = None) -> str:
    """Severity badge (HTML): three rising bars filled to the level, then the word."""
    level = T.STATUS_LEVEL.get(status, 0)
    bars = "".join(f'<i{"" if i < level else " class=off"}></i>' for i in range(3))
    text = esc(status)
    if swap_key:
        text = f'<span class="sp-swap" data-swap="{esc(swap_key)}"><span>{text}</span></span>'
    return f'<span class="sp-badge {status_class(status)}"><span class="sp-bars" aria-hidden="true">{bars}</span>{text}</span>'


def tag(text: str, status: str) -> str:
    """A short verdict in the badge style, tinted like ``status`` (HTML)."""
    return f'<span class="sp-badge {status_class(status)}">{esc(text)}</span>'


def health_bar(value: float, status: str, marks: Sequence[tuple[float, str]] = (), key: str = "") -> str:
    """Horizontal 0-1 bar (HTML) in the severity colour, with labelled limits below it.

    With a ``key`` the bar glides from its previous length when the value changes.
    """
    v = float(np.clip(value, 0, 1)) if np.isfinite(value) else 0.0
    ticks = "".join(f'<u style="--at:{100 * m:.1f}%"></u>' for m, _ in marks)
    scale = "".join(f'<span style="--at:{100 * m:.1f}%">{esc(label)}</span>' for m, label in marks)
    track = f' data-bar="{esc(key)}"' if key else ""
    return (f'<div class="sp-health {status_class(status)}"><i{track} style="--v:{100 * v:.1f}%"></i>{ticks}</div>'
            + (f'<div class="sp-health-scale">{scale}</div>' if scale else ""))


# --------------------------------------------------------------------------------------------
# KPI band
# --------------------------------------------------------------------------------------------
def _spark(values: Sequence[float], color: str) -> str:
    y = np.asarray(values, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 2:
        return ""
    lo, hi = float(y.min()), float(y.max())
    span = hi - lo
    ys = 28 - 24 * (y - lo) / span if span > 0 else np.full(len(y), 28.0)
    d = "M" + "L".join(f"{100 * i / (len(y) - 1):.1f} {v:.1f}" for i, v in enumerate(ys))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="300" height="34" viewBox="0 0 100 32" preserveAspectRatio="none"><path d="{d}" '
           f'fill="none" stroke="{color}" stroke-width="1.75" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>')
    return f'<img class="sp-spark" alt="" src="data:image/svg+xml,{quote(svg)}">'


def kpi(label: str, value: str, note: str = "", *, trend: str = "", help: str = "", spark: Sequence[float] | None = None,
        status: str = "") -> dict:
    """One figure for ``kpi_band``.

    ``trend`` colours the note: "bad" or "good" for a change that matters, "" for context.
    ``status`` tints value and sparkline with a severity (use it only when the count is not zero).
    """
    return dict(label=label, value=str(value), note=note, trend=trend, help=help, spark=spark, status=status)


def kpi_band(items: Sequence[dict], key: str) -> None:
    """Up to five figures on one surface, separated by space instead of boxes."""
    room = {5: 11, 4: 13}.get(len(items), 18)      # characters that fit at full size
    cells = []
    for i, k in enumerate(items):
        help_html = (f'<button class="sp-help" type="button" aria-label="About {esc(k["label"])}">?<span role="tooltip">{esc(k["help"])}</span></button>'
                     if k["help"] else "")
        cls = {"bad": "up", "good": "down"}.get(k["trend"], "")
        note = f'<div class="sp-kpi-note"><span class="{cls}">{esc(k["note"])}</span></div>' if k["note"] else ""
        spark = _spark(k["spark"], T.STATUS_COLORS.get(k["status"], T.INK_3)) if k["spark"] is not None else ""
        long = " is-long" if len(k["value"]) > room else ""
        roll = f' data-roll="{esc(key)}-{i}"' if re.search(r"\d", k["value"]) else ""
        cells.append(
            f'<div class="sp-kpi {status_class(k["status"]) if k["status"] else ""}" style="--i:{i}">'
            f'<div class="sp-kpi-label">{esc(k["label"])}{help_html}</div>'
            f'<div class="sp-kpi-value{long}"{roll}>{esc(k["value"])}</div>{note}{spark}</div>')
    st.html(f'<div class="{_cls("sp-kpis")}" style="--n:{len(items)}">{"".join(cells)}</div>')


# --------------------------------------------------------------------------------------------
# fleet wall and priority cards
# --------------------------------------------------------------------------------------------
def fleet_wall(units: Sequence[tuple[str, Sequence[dict]]]) -> None:
    """Every pump as one clickable cell, one row per process unit.

    ``units``: (unit name, pumps), each pump a dict with ``id``, ``status``, ``risk`` (0-1 or NaN)
    and ``tip`` (hover text). The strip at the bottom of a cell is the risk, so a healthy pump that
    is creeping up shows before its status changes.
    """
    rows = []
    for unit, pumps in units:
        cells = "".join(
            f'<button type="button" class="sp-cell {status_class(p["status"])}" data-open="{esc(p["id"])}" title="{esc(p["tip"])}" '
            f'aria-label="{esc(p["tip"])}" style="--v:{100 * p["risk"] if np.isfinite(p["risk"]) else 0:.0f}%">'
            f'{esc(p["id"].removeprefix("P-"))}</button>' for p in pumps)
        rows.append(f'<div class="sp-wall-row"><div class="sp-wall-unit">{esc(unit)}</div>'
                    f'<div class="sp-wall-cells" style="--n:{len(pumps)}">{cells}</div></div>')
    legend = "".join(f'<span class="{status_class(s)}"><i></i>{s}</span>' for s in T.STATUS_COLORS)
    st.html(f'<div class="sp-scene"><div class="sp-wall" data-tilt><div class="sp-wall-sheen"></div>{"".join(rows)}'
            f'<div class="sp-legend">{legend}</div></div></div>')


def priority_cards(cards: Sequence[dict]) -> None:
    """Up to three pumps to act on first: ``id, status, service, mode, risk, life, when``."""
    out = []
    for i, c in enumerate(cards):
        out.append(
            f'<div class="sp-card" style="--i:{i + 2}"><button type="button" class="sp-open" data-open="{esc(c["id"])}">'
            f'<span class="sp-open-head"><strong>{esc(c["id"])}</strong>{badge(c["status"])}</span>'
            f'<span class="sp-open-what"><b>{esc(c["mode"])}</b>{esc(c["service"])}</span>'
            f'<span class="sp-open-figs"><span><b>{esc(c["risk"])}</b>7-day risk</span><span><b>{esc(c["life"])}</b>median life left</span></span>'
            f'<span class="sp-more"><span>Open {esc(c["id"])}</span>{ARROW}</span></button></div>')
    st.html(f'<div class="{_cls("sp-stack")}">{"".join(out)}</div>')


# --------------------------------------------------------------------------------------------
# panels and confirmations
# --------------------------------------------------------------------------------------------
def panel(heading: str, body_html: str, aside_html: str = "") -> None:
    """A raised surface with a heading; ``body_html`` and ``aside_html`` are HTML."""
    st.html(f'<section class="{_cls("sp-panel")}"><div class="sp-panel-head"><h3>{esc(heading)}</h3>{aside_html}</div>{body_html}</section>')


def driver_list(drivers: Sequence[dict]) -> str:
    """Driver signals from ``explain.top_drivers`` (HTML): the name, then how far above or below baseline."""
    items = []
    for d in drivers:
        size = "over 20" if abs(d["z"]) > 20 else f"{abs(d['z']):.1f}"
        items.append(f'<li><b>{esc(d["label"])}</b><span class="soft">{size}σ {"above" if d["z"] > 0 else "below"}</span></li>')
    return f'<ul class="sp-drivers">{"".join(items)}</ul><p class="soft">Distance from this pump\'s own healthy baseline.</p>'


def success(heading: str, text: str, event_id: str, confetti: bool = False) -> None:
    """Confirmation with a drawn check mark. ``confetti`` is for completed milestones only.

    ``event_id`` names the event, so the effect plays once even if the page reruns.
    """
    st.html(f'<div class="sp-done" role="status" data-celebrate="{esc(event_id)}"{" data-confetti=1" if confetti else ""}>'
            '<span class="sp-check" aria-hidden="true"></span>'
            f'<div><b>{esc(heading)}</b><p>{esc(text)}</p></div></div>')


# --------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------
# Heights match the blocks they stand in for, so nothing jumps when the content arrives.
_SKELETONS = {"title": ["1fr", 84], "hero": ["5fr 7fr", 500], "kpis": ["1fr", 170], "controls": ["2fr 1fr 1fr", 44],
              "cards": ["1fr 1fr 1fr", 230], "panels": ["3fr 2fr", 300], "chart": ["1fr", 380], "charts": ["1fr 1fr", 380]}


@contextmanager
def loading(message: str, *blocks: str, key: str) -> Iterator[None]:
    """Shimmering status line and skeleton blocks while the body runs.

    Shown once per session and ``key``: afterwards the data is cached, and inserting a skeleton for
    a few milliseconds would only push the page around. It fades in after 120 ms for the same reason.
    """
    done: set = st.session_state.setdefault("_ui_loaded", set())
    if key in done:
        yield
        return
    slot = st.empty()
    rows = "".join('<div class="sp-skel-grid" style="grid-template-columns:' + _SKELETONS[b][0] + '">'
                   + f'<div class="sp-skel" style="height:{_SKELETONS[b][1]}px"></div>' * len(_SKELETONS[b][0].split())
                   + "</div>" for b in blocks)
    slot.html(f'<div class="sp-loading" role="status"><span class="sp-shimmer">{esc(message)}</span>{rows}</div>')
    try:
        yield
        done.add(key)
    finally:
        slot.empty()
