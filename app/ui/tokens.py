"""Design tokens: the only place where dashboard colours, spacing and motion values are defined.

Two rules shape the palette:

* **Colour means "abnormal".** Surfaces, navigation and healthy pumps stay in neutral graphite, so
  the severity colours are the only saturated marks an operator sees when scanning the fleet. The
  primary button is near-white for the same reason: an amber button next to an amber alert would
  compete with it.
* **Series colours are not severity colours.** The categorical set was checked for colour-vision
  deficiency against ``SURFACE_1`` (adjacent pairs; worst case deutan, Delta E 8). Conventional
  alarm limits are drawn in grey because they are the baseline every method is compared with.

``css_variables`` turns the tokens into custom properties (``--sp-...``) for ``styles.css``.
``.streamlit/config.toml`` repeats a few of them, because Streamlit reads its theme before Python
runs; ``tests/test_dashboard.py`` checks that the two agree.
"""

from __future__ import annotations

# ---- surfaces and ink ---------------------------------------------------------------------------
CANVAS = "#0e1012"
SIDEBAR = "#0b0d0e"
SURFACE_1 = "#15181b"
SURFACE_2 = "#1c2024"
SURFACE_3 = "#262b30"
WHITE = "#ffffff"
INK = "#eef1f3"
INK_2 = "#b1b9c0"
INK_3 = "#88919a"
RULE = "#2a2f34"            # chart grid and the rare divider
ACCENT = "#1ba6c0"          # Sentinel's own series, selection
ACCENT_SOFT = "#7fd0df"     # links, focus rings and accent text on dark surfaces
POSITIVE = "#4d9a4f"
GOOD_INK = "#9fd3a1"

# ---- severity (status of a pump) ----------------------------------------------------------------
STATUS_COLORS = {"Critical": "#e5484d", "Alert": "#ee7b3a", "Watch": "#d9ac3f", "Normal": "#5f7a74",
                 "Offline": "#4c545b"}
# The same hues lightened for text, at least 4.5:1 on the tinted badge background.
STATUS_INK = {"Critical": "#ff9a9c", "Alert": "#ffac7c", "Watch": "#ecca78", "Normal": "#a9beb8",
              "Offline": "#a4adb5"}
# Darker steps for the chips inside data tables, where Streamlit always writes white text.
STATUS_CHIP = {"Critical": "#b3383c", "Alert": "#a34d1c", "Watch": "#7d6218", "Normal": "#3a4a47", "Offline": "#343a40"}
STATUS_LEVEL = {"Critical": 3, "Alert": 2, "Watch": 1, "Normal": 0, "Offline": 0}   # filled bars in a badge

# ---- series -------------------------------------------------------------------------------------
METHOD_COLORS = {"hybrid": ACCENT, "ml": "#7a6fe0", "mspc": "#4d9a4f", "iforest": "#d45f95", "rule": INK_3,
                 "reactive": "#c9ced3"}
MODE_COLORS = {"bearing": ACCENT, "misalignment": "#7a6fe0", "cavitation": "#4d9a4f", "winding": "#d45f95",
               "sudden": "#c9ced3", "none": "#5d666e"}
TRUTH = INK                 # "what really happened" drawn next to a prediction
SIGNAL = "#8fb3c9"          # raw sensor traces
REFERENCE = INK_3           # limits, chance lines, baselines
NEUTRAL_MARK = "#5d666e"    # marks that carry no message of their own
FAILURE = STATUS_COLORS["Critical"]
PM = "#5a9bd5"              # preventive maintenance
ABOVE, BELOW = STATUS_COLORS["Critical"], "#5a9bd5"   # diverging pair of the driver charts

# ---- space, shape, depth ------------------------------------------------------------------------
# card: inside a surface. band: between blocks of a page. section: above a section heading (band + extra).
SPACE = {"card": "24px", "band": "28px", "section": "20px"}
RADIUS = {"s": "6px", "m": "10px", "l": "16px"}
HIT = "44px"                # minimum interactive target
SHADOWS = {
    # One light source, above and slightly left: every raised surface uses the same direction.
    "rest": "0 1px 0 rgba(255,255,255,.035) inset, 0 1px 2px rgba(0,0,0,.28)",
    "lift": "0 1px 0 rgba(255,255,255,.06) inset, 3px 14px 28px -10px rgba(0,0,0,.55)",
    "float": "0 1px 0 rgba(255,255,255,.07) inset, 6px 24px 48px -12px rgba(0,0,0,.65)",
}
LAYERS = {"grain": "1", "tooltip": "60", "effects": "1000"}

# ---- motion -------------------------------------------------------------------------------------
EASINGS = {
    "out": "cubic-bezier(.16,1,.3,1)",            # reveals: fast start, long settle
    "in-out": "cubic-bezier(.65,0,.35,1)",        # loops and changes that stay in place
    "spring": "cubic-bezier(.34,1.4,.64,1)",      # small overshoot: menus, lifts, digits
    "press": "cubic-bezier(.3,0,.5,1)",
}
DURATIONS = {"press": "90ms", "micro": "180ms", "menu": "240ms", "reveal": "460ms"}
HEADLINE_HOLD_MS = 250      # the headline stands alone this long before the cards follow
STAGGER_MS = 75
CHART_TRANSITION_MS = 420


def rgba(hex_color: str, alpha: float) -> str:
    """``#rrggbb`` with an alpha channel, for Plotly fills and tinted surfaces."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha:g})"


def css_variables() -> str:
    """All tokens the stylesheet uses, as a ``:root`` block."""
    pairs: dict[str, str] = {
        "canvas": CANVAS, "surface-1": SURFACE_1, "surface-2": SURFACE_2, "surface-3": SURFACE_3, "white": WHITE,
        "ink": INK, "ink-2": INK_2, "ink-3": INK_3, "rule": RULE, "accent": ACCENT, "accent-soft": ACCENT_SOFT,
        "positive": POSITIVE, "good-ink": GOOD_INK, "hit": HIT, "hold": f"{HEADLINE_HOLD_MS}ms",
        "stagger": f"{STAGGER_MS}ms",
    }
    for name, group in (("space", SPACE), ("radius", RADIUS), ("shadow", SHADOWS), ("z", LAYERS), ("ease", EASINGS), ("dur", DURATIONS)):
        pairs |= {f"{name}-{k}": v for k, v in group.items()}
    for status, color in STATUS_COLORS.items():
        key = status.lower()
        pairs |= {key: color, f"{key}-ink": STATUS_INK[status], f"{key}-tint": rgba(color, 0.16)}
    return ":root{" + "".join(f"--sp-{k}:{v};" for k, v in pairs.items()) + "}"
